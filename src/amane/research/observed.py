"""Track live provider availability without retaining queries or credentials."""

from amane.research.base import SearchAuthenticationError, SearchError


class ObservedSearchProvider:
    def __init__(self, provider, report, display_name=None):
        self._provider = provider
        self._report = report
        self.display_name = display_name

    def search(self, query, count=5):
        try:
            results = self._provider.search(query, count=count)
        except SearchAuthenticationError:
            self._report("authentication failed")
            raise
        except SearchError:
            self._report("last request failed")
            raise
        self._report("authenticated; operational (live search succeeded)")
        return results

    def close(self):
        self._provider.close()
