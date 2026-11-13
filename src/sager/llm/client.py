"""LLM client for SAGER recommendation and policy updates."""
import os
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from datetime import datetime
from openai import AzureOpenAI, OpenAI

class LLMClient:
    """Chat completion requests with structured responses and retries."""

    def __init__(
        self,
        api_endpoint: Optional[str]=None,
        api_key: Optional[str]=None,
        api_version: str='2024-02-15-preview',
        model: str='gpt-4o-mini',
        provider_name: str='azure_openai',
        save_conversations: bool=False,
        conversation_log_path: Optional[str]=None,
    ):
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.api_version = api_version
        self.model = model
        self.provider_name = provider_name
        if not self.api_endpoint:
            if provider_name == 'azure_openai':
                self.api_endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
            else:
                self.api_endpoint = os.getenv('OPENAI_API_BASE') or os.getenv('OPENAI_BASE_URL')
        if not self.api_key:
            if provider_name == 'azure_openai':
                self.api_key = os.getenv('AZURE_OPENAI_API_KEY')
            else:
                self.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('TOGETHER_API_KEY') or os.getenv('ANYSCALE_API_KEY')
        if not self.api_endpoint or not self.api_key:
            raise ValueError(f'API credentials not provided for {provider_name}. Please set endpoint and api_key, or use environment variables.')
        if provider_name == 'azure_openai':
            self.client = AzureOpenAI(
                azure_endpoint=self.api_endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
            )
        else:
            self.client = OpenAI(base_url=self.api_endpoint, api_key=self.api_key)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0
        self.save_conversations = save_conversations
        self.conversation_log_path = conversation_log_path
        self.conversation_count = 0
        if self.save_conversations and self.conversation_log_path:
            log_path = Path(self.conversation_log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f'💬 Conversation logging enabled: {log_path}')

    def _log_conversation(
        self,
        messages: List[Dict[str, str]],
        response: str,
        metadata: Optional[Dict]=None,
    ):
        """Log a conversation to file (JSONL format)"""
        if not self.save_conversations or not self.conversation_log_path:
            return
        self.conversation_count += 1
        log_entry = {
            'id': self.conversation_count,
            'timestamp': datetime.now().isoformat(),
            'model': self.model,
            'messages': messages,
            'response': response,
            'metadata': metadata or {},
        }
        try:
            with open(self.conversation_log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f'Warning: Failed to log conversation: {type(e).__name__}')

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float]=0.7,
        max_tokens: int=4000,
        json_schema: Optional[Dict]=None,
        max_retries: int=5,
    ) -> str:
        """Generate a completion, retrying rate-limit errors."""
        import time
        kwargs = {'model': self.model, 'messages': messages}
        if 'gpt-5' in self.model.lower() or 'nano' in self.model.lower():
            kwargs['max_completion_tokens'] = max_tokens
        else:
            kwargs['max_tokens'] = max_tokens
        if temperature is not None and 'nano' not in self.model.lower():
            kwargs['temperature'] = temperature
        if json_schema:
            kwargs['response_format'] = {'type': 'json_schema', 'json_schema': json_schema}
        for attempt in range(max_retries):
            try:
                completion = self.client.chat.completions.create(**kwargs)
                response = completion.choices[0].message.content
                if hasattr(completion, 'usage'):
                    usage = completion.usage
                    if usage:
                        prompt_tokens = getattr(usage, 'prompt_tokens', None)
                        completion_tokens = getattr(usage, 'completion_tokens', None)
                        input_tokens = getattr(usage, 'input_tokens', None)
                        output_tokens = getattr(usage, 'output_tokens', None)
                        if prompt_tokens is None and input_tokens is not None:
                            prompt_tokens = input_tokens
                        if completion_tokens is None and output_tokens is not None:
                            completion_tokens = output_tokens
                        self.total_input_tokens += prompt_tokens or 0
                        self.total_output_tokens += completion_tokens or 0
                        self.total_requests += 1
                self._log_conversation(
                    messages=messages,
                    response=response,
                    metadata={
                        'temperature': temperature,
                        'max_tokens': max_tokens,
                        'has_json_schema': json_schema is not None,
                        'usage': {'prompt_tokens': getattr(completion.usage, 'prompt_tokens', None) if hasattr(completion, 'usage') else None, 'completion_tokens': getattr(completion.usage, 'completion_tokens', None) if hasattr(completion, 'usage') else None} if hasattr(completion, 'usage') else None,
                    },
                )
                return response
            except Exception as e:
                error_str = str(e)
                if '429' in error_str or 'RateLimitReached' in error_str or 'rate_limit' in error_str.lower():
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        print(
                            f'Rate limit hit (attempt {attempt + 1}/{max_retries}), waiting {wait_time}s...',
                        )
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f'Rate limit error after {max_retries} attempts')
                        raise
                print(f'Error calling LLM: {type(e).__name__}')
                raise
        raise Exception(f'Failed after {max_retries} attempts')

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        properties: Dict[str, Dict],
        temperature: Optional[float]=0.7,
        max_tokens: int=4000,
        debug_logger=None,
    ) -> Dict:
        """Generate JSON response from LLM"""
        if debug_logger:
            debug_logger('\n>>> LLM INPUT (Messages) <<<')
            for (i, msg) in enumerate(messages, 1):
                debug_logger(f"[Message {i}] Role: {msg.get('role', 'unknown')}")
                content = msg.get('content', '')
                if len(content) > 2000:
                    debug_logger(
                        f'Content (first 2000 chars):\n{content[:2000]}\n... (truncated, total {len(content)} chars)',
                    )
                else:
                    debug_logger(f'Content:\n{content}')
                debug_logger('')
            debug_logger('>>> LLM Schema (Properties) <<<')
            debug_logger(json.dumps(properties, indent=2, ensure_ascii=False))
        json_schema = {
            'name': 'response',
            'strict': True,
            'schema': {
                'type': 'object',
                'properties': properties,
                'required': list(properties.keys()),
                'additionalProperties': False,
            },
        }
        for (prop_name, prop_val) in properties.items():
            if prop_val.get('type') == 'object' and 'additionalProperties' not in prop_val:
                prop_val['additionalProperties'] = False
        response_text = self.generate(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_schema=json_schema,
        )
        try:
            response_dict = json.loads(response_text)
            if debug_logger:
                debug_logger('\n>>> LLM OUTPUT (Parsed JSON) <<<')
                debug_logger(json.dumps(response_dict, indent=2, ensure_ascii=False))
                debug_logger('')
            return response_dict
        except json.JSONDecodeError as e:
            print(f'Error parsing JSON: {type(e).__name__}')
            if debug_logger:
                debug_logger(f'\n❌ JSON Parse Error: {type(e).__name__}')
                debug_logger(f'Raw response:\n{response_text}')
            raise

    def get_token_stats(self) -> Dict[str, int]:
        return {
            'total_input_tokens': self.total_input_tokens,
            'total_output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens,
            'total_requests': self.total_requests,
            'avg_input_tokens': self.total_input_tokens / self.total_requests if self.total_requests > 0 else 0,
            'avg_output_tokens': self.total_output_tokens / self.total_requests if self.total_requests > 0 else 0,
        }

    def reset_token_stats(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0
