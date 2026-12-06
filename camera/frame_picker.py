"""Choose the next camera image to detect on, preferring LiDAR-paired ones
(no ROS; used by camera_detector_node.py when sync_topic is set).

Why: the 2nd dataset has the camera at 30 Hz and one 360° scan per 100 ms;
fusion is possible only on the camera frame whose stamp equals a scan stamp
(/lidar/merge_sync names it). The node can detect about 15-18 images per
second, so "newest image wins" skipped the paired image of 42-60 % of the
scans at the real-time rate (S06, S09, S10, 2026-12-06): every LiDAR frame
without fusion had its paired image skipped by the camera node.

Rule (images kept in stamp order, at most buffer_size):
    oldest image is paired (its stamp came on merge_sync)  -> detect it
    oldest image is known unpaired: a LATER camera stamp came on merge_sync
        (the merge node handles camera frames in order), or no merge_sync
        came within sync_wait_s of receiving it
            -> detect it if it is the only image (the node is idle),
               else skip it
    otherwise (its merge_sync may still come)               -> wait
Images are detected in stamp order, so the fusion node never sees a later
camera stamp before a paired one it is still waiting for.
A camera stamp going backwards (bag loop / restart) clears the state.
"""

from collections import Counter, OrderedDict, deque


class FramePicker:

    def __init__(self, buffer_size=15, sync_wait_s=0.2, max_synced=300):
        self.buffer_size = int(buffer_size)
        self.sync_wait_s = float(sync_wait_s)
        self.images = OrderedDict()      # stamp -> (item, received_s)
        self.synced = set()
        self.sync_order = deque()
        self.max_synced = int(max_synced)
        self.latest_sync = None
        self.counts = Counter()

    def reset(self):
        dropped = list(self.images)
        self.images.clear()
        self.synced.clear()
        self.sync_order.clear()
        self.latest_sync = None
        self.counts["reset"] += 1
        return dropped

    def add_image(self, stamp, item, now):
        """Buffer one image; returns the stamps dropped without detection."""
        dropped = []
        if self.images:
            last = next(reversed(self.images))
            if stamp == last:
                self.counts["duplicate"] += 1
                return dropped
            if stamp < last:
                dropped += self.reset()
        self.images[stamp] = (item, now)
        while len(self.images) > self.buffer_size:
            old, _ = self.images.popitem(last=False)
            dropped.append(old)
            self.counts["evicted"] += 1
        return dropped

    def add_sync(self, stamp):
        if self.latest_sync is not None and stamp < self.latest_sync:
            self.synced.clear()
            self.sync_order.clear()
            self.latest_sync = None
        self.synced.add(stamp)
        self.sync_order.append(stamp)
        while len(self.sync_order) > self.max_synced:
            self.synced.discard(self.sync_order.popleft())
        self.latest_sync = stamp if self.latest_sync is None else max(
            self.latest_sync, stamp)

    def pick(self, now):
        """(item or None, dropped stamps, seconds to wait or None).

        item None and wait None: nothing buffered."""
        dropped = []
        while self.images:
            stamp, (item, received) = next(iter(self.images.items()))
            if stamp in self.synced:
                del self.images[stamp]
                self.counts["paired"] += 1
                return item, dropped, None
            resolved = self.latest_sync is not None and self.latest_sync > stamp
            waited = now - received
            if resolved or waited >= self.sync_wait_s:
                del self.images[stamp]
                if not self.images:
                    self.counts["unpaired" if resolved else "sync_timeout"] += 1
                    return item, dropped, None
                dropped.append(stamp)
                self.counts["skipped_unpaired"] += 1
                continue
            return None, dropped, self.sync_wait_s - waited
        return None, dropped, None
