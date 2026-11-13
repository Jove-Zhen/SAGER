"""Goodreads uses the same book metadata signal extraction as Books."""

from sager.skills.meta_parsers.books_parser import BooksMetaParser

class GoodReadsMetaParser(BooksMetaParser):
    """Extract book-domain signals for Goodreads catalogue items."""
    pass
