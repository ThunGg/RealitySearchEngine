from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from rse.db import connect_database

LOG = logging.getLogger("rse.web")


class LocationEnricher:
    def __init__(self, paths, sources, geocoder, debug=False):
        self.paths, self.sources, self.geocoder, self.debug = (
            paths,
            sources,
            geocoder,
            debug,
        )

    def fill(self, result: dict) -> None:
        """Complete result locations from local records, then OneMap when configured."""
        database = self.paths.locations
        if self.debug:
            LOG.info("Location database: %s (exists=%s)", database, database.is_file())
        rows = []
        if database.is_file() and self.paths.admin_key.is_file():
            locations = self.sources.list_sources()
            rows = [
                (item["postal_code"], item["latitude"], item["longitude"]) for item in locations
            ]
        elif database.is_file():
            with closing(connect_database(database, readonly=True)) as conn:
                rows = conn.execute(
                    "SELECT postal_code, latitude, longitude FROM sources WHERE postal_code IS NOT NULL AND latitude IS NOT NULL AND longitude IS NOT NULL"
                ).fetchall()
        by_postal = {
            str(code): (lat, lon)
            for code, lat, lon in rows
            if code is not None and lat is not None and (lon is not None)
        }
        by_coords = {
            (round(lat, 6), round(lon, 6)): str(code)
            for code, lat, lon in rows
            if code is not None and lat is not None and (lon is not None)
        }
        pending: dict[tuple, list[dict]] = {}
        for source in result.get("sources", []):
            location = source.get("location") or {}
            postal, lat, lon = (
                location.get("postal_code"),
                location.get("latitude"),
                location.get("longitude"),
            )
            if (lat is None or lon is None) and postal:
                coordinates = by_postal.get(str(postal))
                if coordinates:
                    location["latitude"], location["longitude"] = coordinates
                    if self.debug:
                        LOG.info(
                            "Source %s: postal %s -> local coordinates %s",
                            source.get("source_id"),
                            postal,
                            coordinates,
                        )
                else:
                    pending.setdefault(("postal", str(postal)), []).append(location)
            elif lat is not None and lon is not None and (not postal):
                code = by_coords.get((round(float(lat), 6), round(float(lon), 6)))
                if code:
                    location["postal_code"] = code
                    if self.debug:
                        LOG.info(
                            "Source %s: local coordinates -> postal %s",
                            source.get("source_id"),
                            code,
                        )
                else:
                    pending.setdefault(("coords", float(lat), float(lon)), []).append(location)
            elif self.debug and (not postal) and (lat is None or lon is None):
                LOG.info(
                    "Source %s: no postal code or complete coordinates to convert",
                    source.get("source_id"),
                )
        if not pending:
            return
        if not self.geocoder.token_provider.available():
            LOG.info("OneMap lookup skipped: no token or credentials configured")
            return

        def lookup(key):
            return (
                self.geocoder.postal_coordinates(key[1])
                if key[0] == "postal"
                else self.geocoder.coordinates_postal(key[1], key[2])
            )

        with ThreadPoolExecutor(max_workers=min(8, len(pending))) as pool:
            for key, value in zip(pending, pool.map(lookup, pending)):
                if value is None:
                    if self.debug:
                        LOG.info("Location conversion unresolved for %s", key)
                    continue
                for location in pending[key]:
                    if key[0] == "postal":
                        location["latitude"], location["longitude"] = value
                    else:
                        location["postal_code"] = value
