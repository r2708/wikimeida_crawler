"""
Collectors package.

Each collector module provides a `collect(config)` generator that yields
unified schema records from a specific data source.

Import collectors explicitly as needed:

    from collectors import wikipedia
    from collectors import common_crawl
    from collectors import gutenberg
    from collectors import the_stack
    from collectors import stackexchange
    from collectors import github_code
"""
