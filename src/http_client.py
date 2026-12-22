import random
import time

from nba_api.stats.endpoints import PlayByPlayV3


def sleep_between_calls(seconds=1.0):
    time.sleep(seconds)


def fetch_pbp_v3(game_id, max_retries=5, pause=1.0):
    last_error = None

    for attempt in range(max_retries):
        try:
            # sleep so nba api does not rate limit
            sleep_between_calls(pause)
            endpoint = PlayByPlayV3(game_id=game_id, timeout=60)
            df = endpoint.play_by_play.get_data_frame()
            raw_json = endpoint.nba_response.get_dict()
            return df, raw_json
        except Exception as exc:
            last_error = exc
            # backoff and retry
            wait = pause * (2**attempt) + random.uniform(0, 0.5)
            time.sleep(wait)

    raise RuntimeError(f"PBP failed for {game_id}: {last_error}")