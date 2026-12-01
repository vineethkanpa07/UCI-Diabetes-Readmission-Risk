import json
import logging

import fakeredis

logger = logging.getLogger(__name__)

# data doesn't change while the app runs (only on upload), so a long TTL is fine
TTL_SECONDS = 600


class CohortCache:
    def __init__(self):
        self.client = fakeredis.FakeRedis(decode_responses=True)

    def make_key(self, filters):
        """Build the key from sorted params so the same query always hits."""
        parts = [f"{k}={v}" for k, v in sorted(filters.items()) if v is not None]
        return "cohort:" + "&".join(parts)

    def get(self, filters):
        key = self.make_key(filters)
        cached = self.client.get(key)
        if cached is None:
            logger.debug(f"Cache MISS for {key}")
            return None
        logger.debug(f"Cache HIT for {key}")
        return json.loads(cached)

    def set(self, filters, response):
        self.client.set(self.make_key(filters), json.dumps(response), ex=TTL_SECONDS)

    def invalidate(self):
        self.client.flushdb()
        logger.debug("Cleared cohort cache")
