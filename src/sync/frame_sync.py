from typing import Any, Iterable, Iterator, List, Optional, Tuple


FrameWithTs = Tuple[Any, int]
SyncedTriplet = Tuple[Optional[Any], Optional[Any], Optional[Any], int]


def _peekable(it: Iterable[FrameWithTs]) -> Iterator[FrameWithTs]:
    for item in it:
        yield item


def sync_frames(camera_streams: List[Iterable[FrameWithTs]], tolerance_ms: int) -> List[SyncedTriplet]:
    """Synchronize frames from multiple camera streams by timestamps.

    Each stream yields (frame, timestamp_ms). We use cam0 as reference and, for each
    reference timestamp, select nearest frames from other cams if within tolerance.
    If not, None is used for that camera.
    """
    if len(camera_streams) != 3:
        raise ValueError("Expected exactly 3 camera streams")

    iters = [iter(_peekable(s)) for s in camera_streams]
    buffers: List[Optional[FrameWithTs]] = [None, None, None]
    results: List[SyncedTriplet] = []

    def next_item(idx: int) -> Optional[FrameWithTs]:
        try:
            return next(iters[idx])
        except StopIteration:
            return None

    # Prime buffers
    for i in range(3):
        buffers[i] = next_item(i)

    while buffers[0] is not None:
        ref_frame, ref_ts = buffers[0]

        matched = [ref_frame, None, None]
        # For cams 1 and 2, consume until the timestamp is just past ref_ts, then choose closer of prev/current
        for cam_idx in (1, 2):
            prev = buffers[cam_idx]
            curr = next_item(cam_idx)
            while curr is not None and curr[1] < ref_ts:
                prev = curr
                curr = next_item(cam_idx)
            # Choose closer of prev vs curr
            best: Optional[FrameWithTs] = None
            if prev is not None and curr is not None:
                best = prev if abs(prev[1] - ref_ts) <= abs(curr[1] - ref_ts) else curr
                # Keep the other as buffer for next loop
                buffers[cam_idx] = curr if best is prev else prev
            elif prev is not None:
                best = prev
                buffers[cam_idx] = None
            else:
                best = curr
                buffers[cam_idx] = None

            if best is not None and abs(best[1] - ref_ts) <= tolerance_ms:
                matched[cam_idx] = best[0]
            else:
                matched[cam_idx] = None

        results.append((matched[0], matched[1], matched[2], ref_ts))
        # Advance reference cam
        buffers[0] = next_item(0)

    return results
