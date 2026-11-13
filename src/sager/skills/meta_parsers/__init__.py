"""Select metadata signal parsers for statistical policy Skill initialization."""

from typing import Optional

class BaseMetaParser:
    """所有数据集 metadata 解析器的基类。"""

    def parse(self, item_id: int, metadata: dict) -> dict:
        """Extract domain signals for a catalogue item ID and its public metadata."""
        raise NotImplementedError

def get_meta_parser(dataset_name: str) -> Optional[BaseMetaParser]:
    """Return the specialized parser; Yelp and unrecognized names use built-in Yelp patterns."""
    name_lower = dataset_name.lower()
    if "books" in name_lower:
        from sager.skills.meta_parsers.books_parser import BooksMetaParser
        return BooksMetaParser()
    if "goodreads" in name_lower:
        from sager.skills.meta_parsers.goodreads_parser import GoodReadsMetaParser
        return GoodReadsMetaParser()
    if "movietv" in name_lower or "movie" in name_lower:
        from sager.skills.meta_parsers.movietv_parser import MovieTVMetaParser
        return MovieTVMetaParser()

    return None

__all__ = ["BaseMetaParser", "get_meta_parser"]
