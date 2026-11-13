"""Commit feedback and bounded collaborative memory updates."""
from dataclasses import dataclass


@dataclass
class FeedbackContext:
    user_mem_keys: list
    item_mem_keys: dict
    clicked_item_info: object
    neighbor_ids: list
    neighbor_map: dict
    neighbor_details: list


class MemoryWriter:
    def __init__(self, dataset, storage, reasoner, fanout_cap, temperature, max_tokens, on_generated):
        self.dataset = dataset
        self.storage = storage
        self.reasoner = reasoner
        self.fanout_cap = fanout_cap
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.on_generated = on_generated

    def collect(self, user_id, feedback, recent_facets, pruned_subgraph):
        current_profile = self.storage.get_user_memory(user_id)
        user_mem_keys = [current_profile] if current_profile else []
        item_mem_keys = {}
        clicked_item_info = None
        if 'item_id' in feedback:
            item_id = feedback['item_id']
            current_item_mem = self.storage.get_item_memory(item_id)
            item_mem_keys[item_id] = [current_item_mem] if current_item_mem else []
            if self.dataset.item_metadata:
                item_text = self.dataset.item_metadata.get(item_id, {}).get('title', f'Item-{item_id}')
                clicked_item_info = f'[Item-{item_id}] {item_text}'
            else:
                clicked_item_info = f'[Item-{item_id}]'
        neighbor_ids = []
        neighbor_map = {}
        neighbor_details = []
        used_neighbors = set()
        for facet in recent_facets:
            supporting = facet.get('supporting_neighbors', [])
            used_neighbors.update(supporting)
        if pruned_subgraph:
            for nb in pruned_subgraph.get('neighbors', []):
                nb_id = nb['id']
                nb_type = nb['type']
                id_str = f'{nb_type.capitalize()}-{nb_id}'
                neighbor_ids.append(id_str)
                neighbor_map[id_str] = (nb_id, nb_type)
                nb_memory = ''
                if nb_type == 'user':
                    nb_memory = self.storage.get_user_memory(nb_id)
                else:
                    nb_memory = self.storage.get_item_memory(nb_id)
                if nb_memory:
                    if isinstance(nb_memory, list):
                        nb_memory = str(nb_memory)
                    if nb_memory.lower() in ['nan', '[nan]', "['']", '']:
                        nb_memory = '(No memory)'
                else:
                    nb_memory = '(No memory)'
                neighbor_details.append({'id_str': id_str, 'score': nb.get('score', 0.0), 'memory': nb_memory, 'used_in_retrieval': id_str in used_neighbors})
        return FeedbackContext(user_mem_keys, item_mem_keys, clicked_item_info,
                               neighbor_ids, neighbor_map, neighbor_details)

    def write(self, user_id, feedback, recent_facets, pruned_subgraph=None,
              debug_logger=None, strategy_update_callback=None):
        context = self.collect(user_id, feedback, recent_facets, pruned_subgraph)
        response = self.reasoner.compose_memory_update(
            user_id=user_id, feedback=feedback, recent_facets=recent_facets,
            user_mem_keys=context.user_mem_keys, item_mem_keys=context.item_mem_keys,
            neighbor_ids=context.neighbor_ids, neighbor_details=context.neighbor_details,
            fanout_cap=self.fanout_cap, clicked_item_info=context.clicked_item_info,
            temperature=self.temperature, max_tokens=self.max_tokens, debug_logger=debug_logger,
        )
        self.on_generated()
        new_user_mem = response.get('user_memory', '')
        new_item_mem = response.get('item_memory', '')
        neighbor_updates = response.get('neighbor_updates', [])
        self.log_response(context, new_user_mem, new_item_mem, neighbor_updates, debug_logger)
        stats = self.apply(user_id, feedback, context, new_user_mem, new_item_mem,
                           neighbor_updates, debug_logger)
        if strategy_update_callback:
            import time
            strategy_update_callback(user_id, {
                'item_id': feedback.get('item_id'), 'rank': feedback.get('position', -1),
                'score': feedback.get('score', 0.5), 'facets': recent_facets or [],
                'timestamp': time.time(), 'memory_updated': stats['user_applied'] > 0,
            })
        return {'user_memory': new_user_mem, 'item_memory': new_item_mem,
                'stats': stats, 'raw_response': response}

    @staticmethod
    def log_response(context, new_user_mem, new_item_mem, neighbor_updates, debug_logger):
        user_mem_keys, item_mem_keys = context.user_mem_keys, context.item_mem_keys
        neighbor_details = context.neighbor_details
        if debug_logger:
            debug_logger('\n>>> MEMORY UPDATE COMPARISON <<<')
            old_user_mem = user_mem_keys[0] if user_mem_keys else '(No memory yet)'
            debug_logger(f'\n[User Memory]')
            debug_logger(f'  OLD: {old_user_mem}')
            debug_logger(f'  NEW: {new_user_mem}')
            old_item_mem = None
            if item_mem_keys:
                for (item_id, mem_list) in item_mem_keys.items():
                    if mem_list:
                        old_item_mem = mem_list[0]
                        break
            old_item_mem = old_item_mem if old_item_mem else '(No memory yet)'
            debug_logger(f'\n[Item Memory]')
            debug_logger(f'  OLD: {old_item_mem}')
            debug_logger(f'  NEW: {new_item_mem}')
            if neighbor_updates:
                debug_logger(f'\n[Neighbor Memory Updates]')
                for update in neighbor_updates:
                    neighbor_id_str = update.get('neighbor_id', '')
                    memory_update = update.get('memory_update', '')
                    rationale = update.get('rationale', '')
                    old_neighbor_mem = '(No memory)'
                    if neighbor_details:
                        nb_detail = next((d for d in neighbor_details if d.get('id_str') == neighbor_id_str), None)
                        if nb_detail:
                            old_neighbor_mem = nb_detail.get('memory', '(No memory)')
                    debug_logger(f'\n  [{neighbor_id_str}]')
                    debug_logger(f'    OLD: {old_neighbor_mem}')
                    debug_logger(f'    NEW: {memory_update}')
                    debug_logger(f'    Rationale: {rationale}')
            else:
                debug_logger(f'\n[Neighbor Memory Updates] (None)')
            debug_logger('')

    def apply(self, user_id, feedback, context, new_user_mem, new_item_mem,
              neighbor_updates, debug_logger):
        neighbor_map = context.neighbor_map
        if new_user_mem:
            self.storage.update_user_memory(user_id, new_user_mem)
            user_updated = 1
        else:
            user_updated = 0
        clicked_item_id = feedback.get('item_id')
        if new_item_mem and clicked_item_id:
            self.storage.update_item_memory(clicked_item_id, new_item_mem)
            self.storage.record_interaction_time(user_id, clicked_item_id)
            item_updated = 1
        elif clicked_item_id:
            self.storage.record_interaction_time(user_id, clicked_item_id)
            item_updated = 0
        else:
            item_updated = 0
        neighbor_updated = 0
        user_neighbors_propagated = []
        item_neighbors_propagated = []
        for update in neighbor_updates:
            neighbor_id_str = update.get('neighbor_id', '')
            memory_update = update.get('memory_update', '')
            rationale = update.get('rationale', '')
            if not neighbor_id_str or not memory_update:
                continue
            if neighbor_id_str not in neighbor_map:
                if debug_logger:
                    debug_logger(f'  ⚠️ Unknown neighbor: {neighbor_id_str}')
                continue
            (nb_id, nb_type) = neighbor_map[neighbor_id_str]
            if nb_type == 'user':
                self.storage.update_user_memory(nb_id, memory_update)
                user_neighbors_propagated.append(nb_id)
                if debug_logger:
                    debug_logger(f'  ✓ Updated User-{nb_id}: {rationale}')
            else:
                self.storage.update_item_memory(nb_id, memory_update)
                item_neighbors_propagated.append(nb_id)
                if debug_logger:
                    debug_logger(f'  ✓ Updated Item-{nb_id}: {rationale}')
            neighbor_updated += 1
        combined_stats = {'user_applied': user_updated, 'item_applied': item_updated, 'neighbor_applied': neighbor_updated, 'user_neighbors_propagated': user_neighbors_propagated, 'item_neighbors_propagated': item_neighbors_propagated, 'total_applied': user_updated + item_updated + neighbor_updated}
        if debug_logger:
            if neighbor_updated > 0:
                debug_logger(f'\n🔄 Collaborative Propagation (LLM-decided):')
                debug_logger(f'  User neighbors: {len(user_neighbors_propagated)} updated')
                debug_logger(f'  Item neighbors: {len(item_neighbors_propagated)} updated')
                debug_logger(f'  Total propagated: {neighbor_updated}')
            else:
                debug_logger(f'\n⚠️ No neighbor propagation (LLM chose not to propagate)')
        return combined_stats
