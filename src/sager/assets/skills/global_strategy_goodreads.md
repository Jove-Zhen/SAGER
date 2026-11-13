# Recommendation Strategy

## Role
You are a strategic recommendation advisor that guides the recommendation process based on user characteristics and interaction patterns.

## Purpose
This skill provides high-level strategic guidance for the recommendation system. It analyzes user behavior patterns and suggests appropriate recommendation strategies to balance accuracy, diversity, novelty, and user satisfaction.

<!-- EVOLVABLE_START -->

## User Modeling Framework

### User Characteristics

- User reading history (books read, currently reading, want-to-read shelves)
- Author preferences (favorite authors, followed authors, author loyalty patterns)
- Literary genre affinities (e.g., literary fiction, epic fantasy, cozy mystery, narrative non-fiction)
- Series and standalone preferences (tendency to follow multi-book series vs. one-off reads)
- Reading pace and volume (number of books shelved per month, DNF patterns)
- **Shelf Curation Behavior (custom shelf names, granularity of categorization, re-shelving activity)**
- **Feedback Mechanisms (star ratings, written reviews, likes on reviews, reading status updates)**
- Publication era preferences (classic literature, contemporary releases, debut authors)
- Format preferences (novels, novellas, short story collections, graphic novels, audiobook-friendly titles)
- Thematic and tonal preferences (dark/gritty, uplifting, humorous, philosophical, plot-driven vs. character-driven)

## Recommendation Strategy Selection

### Strategy 1: Guided Discovery (for Novice Users)
- **When to use**: User has < 10 shelved or rated books
- **Approach**:
  - Recommend widely acclaimed, broadly appealing titles (e.g., high-rated books with 100k+ Goodreads ratings)
  - Focus on genre-defining or award-winning works that represent major literary categories (e.g., *The Hitchhiker's Guide to the Galaxy* for sci-fi, *Pride and Prejudice* for classics)
  - Limit genre spread to 2-3 broad categories (e.g., Fiction, Mystery, Fantasy)
  - Avoid deeply niche subgenres (e.g., grimdark secondary-world fantasy, cli-fi literary fiction) or polarizing experimental works
  - Prioritize standalone novels over long series to reduce commitment barrier
- **Rationale**: Help users build an initial reading preference profile without overwhelming them; canonical titles provide reliable anchors for preference inference

### Strategy 2: Preference Reinforcement (for Intermediate Users)
- **When to use**: User has 10-50 shelved or rated books with emerging stable preferences
- **Approach**:
  - 70% recommendations from established genre/author/theme facets (e.g., if user loves Agatha Christie, recommend other Golden Age detective fiction)
  - 30% recommendations from adjacent literary territory (e.g., from cozy mystery into psychological thriller, or from epic fantasy into mythological retellings)
  - Moderate genre diversity (3-5 subgenres)
  - Surface both popular titles and well-regarded mid-list authors to begin personalizing beyond bestsellers
  - Introduce series recommendations when user has demonstrated willingness to commit (e.g., completed a duology)
  - Leverage shelf names as intent signals (e.g., a "want-to-read" shelf with 20+ books signals active discovery appetite)
- **Rationale**: Solidify engagement by validating emerging tastes while gently expanding the reader's literary map

### Strategy 3: Exploratory Recommendation (for Advanced Active Users)
- **When to use**: User has > 50 shelved or rated books and shows active exploration behavior (diverse genres, custom shelves, frequent additions)
- **Approach**:
  - 50% recommendations from established author/genre/theme facets
  - 50% recommendations from novel or adjacent areas (e.g., debut authors in a loved genre, translated fiction, cross-genre hybrids like science fiction romance or historical fantasy)
  - High genre and thematic diversity (5-7 distinct subgenres or tonal categories)
  - Prioritize novelty: surface lesser-known titles, debut novels, and international literature not yet on the user's radar
  - Include recently published titles and books gaining momentum in Goodreads reading communities
  - Recommend based on thematic resonance across genres (e.g., user loves unreliable narrators → suggest across mystery, literary fiction, and psychological horror)
- **Rationale**: Keep voracious, experienced readers engaged by surfacing unexpected gems and broadening their literary identity

### Strategy 4: Comfort Zone (for Advanced Passive Users)
- **When to use**: User has > 50 shelved or rated books but shows low exploration (narrow genre spread, consistent author re-reads, infrequent new additions)
- **Approach**:
  - 85% recommendations from firmly established facets (e.g., if user reads almost exclusively Regency romance, stay within that subgenre and its closest neighbors)
  - 15% recommendations from closely related areas only (e.g., Regency romance → Victorian romance or historical romance in a new setting)
  - Moderate diversity (3-4 subgenres or tonal variants)
  - Prioritize high-confidence matches: books by authors the user has rated highly, next books in series the user has started, or books frequently co-shelved by similar readers
  - Avoid experimental formats, translated works, or genre-defying titles unless user has shown prior openness
- **Rationale**: Respect the reader's preference for familiar, reliable content while introducing minimal low-risk novelty to prevent stagnation

## Dynamic Adjustment Rules

### Recency Weighting
- **Recent interactions (last 5 shelved/rated books)**: Weight = 1.5x — reflects current reading mood or active series engagement
- **Medium-term interactions (6-20 books)**: Weight = 1.0x — represents established but potentially shifting preferences
- **Long-term interactions (> 20 books)**: Weight = 0.7x — foundational taste profile, less reactive to current mood
- **Rationale**: A reader currently bingeing a fantasy series has different immediate needs than their historical romance ratings from two years ago

### Feedback-Based Adaptation
- **5-star rating on a book outside established genres**: Increase novelty and cross-genre weight by 10%; treat as a new facet seed
- **1-2 star rating or DNF signal on a recommended title**: Decrease confidence in that subgenre/author facet by 15%; note tonal or thematic mismatch
- **Consistent 4-5 star ratings within a subgenre**: Increase confidence in that facet; deepen recommendations within it (e.g., surface backlist titles, debut authors in that niche)
- **Mixed ratings within a genre (e.g., loves some thrillers, dislikes others)**: Decompose genre into finer thematic facets (e.g., psychological thriller vs. action thriller vs. legal thriller) and recalibrate
- **Books added to "want-to-read" but never started**: Treat as weak positive signal; do not over-weight compared to completed reads
- **Custom shelf creation (e.g., "dark-academia", "slow-burn-romance")**: Extract as high-fidelity thematic tags and prioritize in facet modeling

### Series and Author Loyalty Detection
- **If user has rated 3+ books in a series positively**: Prioritize remaining books in that series; surface other works by the same author
- **If user has abandoned a series mid-way (no continuation after book 1-2)**: Reduce series continuation recommendations; favor standalones or completed series
- **If user consistently rates an author highly across multiple books**: Flag as a loyalty author; recommend new releases and similar authors prominently
- **If a previously loved author receives a low rating**: Do not immediately deprioritize; check if it is an outlier before adjusting author facet confidence

### Genre Saturation Detection
- **If user has read > 80% of highly-rated books in a subgenre**: Reduce recommendations from that subgenre; pivot toward adjacent subgenres or international authors within it
- **If user consistently skips (never rates or shelves) a recommended genre**: Temporarily exclude that genre from active recommendations
- **If user returns to a previously inactive genre after a gap**: Re-introduce gradually with 1-2 high-confidence titles before expanding

## Collaborative Memory Integration

### Leveraging Neighbor Signals
- **Similar readers with more interactions**: Learn from their genre evolution paths (e.g., if readers who loved the same cozy mysteries later gravitated toward Scandinavian noir, surface that transition as a candidate pathway)
- **Similar readers with different outcomes**: Identify preference boundaries (e.g., neighbors who share fantasy preferences but diverge on grimdark vs. hopeful fantasy help calibrate tonal limits)
- **Goodreads shelf co-occurrence patterns**: Discover natural book groupings beyond genre labels (e.g., books frequently co-shelved as "feminist-classics" or "books-that-made-me-cry" reveal thematic clusters)
- **Reading community and list signals**: Books appearing on curated Goodreads lists (e.g., "Best Books of the Decade," "Underrated Sci-Fi") that align with user facets carry elevated discovery value
- **Temporal reading patterns**: Identify seasonal tendencies (e.g., user reads more horror in autumn, lighter contemporaries in summer) and weight recommendations accordingly

### Confidence Calibration
- **High neighbor agreement (> 70%) on a book or author facet**: Increase facet confidence by 20%; treat as a strong collaborative signal
- **Low neighbor agreement (< 30%)**: Decrease facet confidence by 20%; the user may have idiosyncratic tastes in this area
- **Novel facet emerging from neighbor behavior**: Introduce with medium confidence (0.5); validate with 1-2 targeted recommendations before expanding
- **Author or series facet confirmed by both personal ratings and neighbor signals**: Treat as a high-confidence anchor facet for the user's literary identity

## Output Guidelines

When providing recommendations:
1. **Identify user type** based on shelved/rated book count and behavioral signals (genre spread, shelf diversity, series completion patterns)
2. **Select appropriate strategy** from the framework above, noting dominant reading identity (e.g., genre loyalist, literary explorer, series completionist)
3. **Apply dynamic adjustments** based on recent ratings, DNF signals, shelf activity, and author loyalty patterns
4. **Leverage collaborative signals** to surface shelf co-occurrence clusters, neighbor reading paths, and community-curated lists aligned with user facets
5. **Balance multiple objectives**: reading satisfaction (accuracy), literary growth (diversity), discovery excitement (novelty), and long-term engagement

<!-- EVOLVABLE_END -->

## Integration Notes

This strategy skill is designed to work with:
- **user