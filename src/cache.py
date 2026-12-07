import json
import logging

import fakeredis

logger = logging.getLogger(__name__)

COHORT_TTL_SECONDS = 3600


class EncounterCache:
    def __init__(self):
        self.client = fakeredis.FakeRedis(decode_responses=True)

    def make_key(self, limit):
        return f"encounters:limit:{limit}"

    def get(self, limit):
        """Return the cached response dictionary, or None."""
        key = self.make_key(limit)
        cached = self.client.get(key)
        if cached is None:
            logger.debug(f"Cache MISS for {key}")
            return None

        logger.debug(f"Cache HIT for {key}")
        return json.loads(cached)

    def set(self, limit, response):
        """Cache the response dictionary for 90 seconds."""
        key = self.make_key(limit)
        self.client.set(key, json.dumps(response), ex=90)

    def make_cohort_key(self, filters):
        """Build the key from the filters sorted by name, skipping unused ones.

        The same filters in any order give the same key, e.g.
        "cohort:age=[70-80)&gender=Female".
        """
        parts = [f"{name}={value}" for name, value in sorted(filters.items()) if value is not None]
        return "cohort:" + "&".join(parts)

    def get_cohort(self, filters):
        """Return the cached /cohort response for these filters, or None."""
        key = self.make_cohort_key(filters)
        cached = self.client.get(key)
        if cached is None:
            logger.debug(f"Cache MISS for {key}")
            return None

        logger.debug(f"Cache HIT for {key}")
        return json.loads(cached)

    def set_cohort(self, filters, response):
        """Cache the /cohort response for COHORT_TTL_SECONDS."""
        key = self.make_cohort_key(filters)
        self.client.set(key, json.dumps(response), ex=COHORT_TTL_SECONDS)

    def invalidate(self):
        """Remove all cached encounter retrievals."""
        self.client.flushdb()
        logger.debug("Cleared encounter cache")
