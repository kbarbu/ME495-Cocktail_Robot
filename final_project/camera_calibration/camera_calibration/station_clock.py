# BEGIN_CITATION [1]
"""
Measure the robot station's clock offset over SSH.

The calibration CLI uses this module to match image and robot timestamps.
It has no ROS interface.
"""

from select import select
import subprocess
import time


def start_clock_probe(station):
    """
    Start a read-only command that replies with the station time.

    :param station: SSH destination for the robot station.
    :returns: The subprocess with pipes for requests and replies.
    """
    remote_command = 'printf "ready\\n"; while read -r request; do date +%s%N; done'
    return subprocess.Popen(
        ['ssh', '-T', '-o', 'ConnectTimeout=5', '--', station, remote_command],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
    )


def read_reply(probe, timeout):
    """
    Wait for one line from the station clock.

    :param probe: Running SSH subprocess.
    :param timeout: Maximum wait time in seconds.
    :returns: The reply as bytes, with surrounding whitespace removed.
    :raises ValueError: If the reply times out or the SSH connection closes.
    """
    ready, _, _ = select([probe.stdout], [], [], timeout)
    if not ready:
        raise ValueError('No reply from station clock over SSH')
    reply = probe.stdout.readline().strip()
    if not reply:
        raise ValueError('Station clock SSH connection closed')
    return reply


def clock_offset(probe):
    """
    Estimate the station clock offset from the shortest of five round trips.

    :param probe: Running SSH subprocess.
    :returns: Station time minus laptop time, then the round-trip time, both in nanoseconds.
    :raises ValueError: If the clock changes, the reply is invalid, or the round trip is too slow.
    """
    probes = []
    for _ in range(5):
        before = time.time_ns()
        probe.stdin.write(b'time\n')
        stamp = int(read_reply(probe, 2))
        after = time.time_ns()
        if after < before:
            raise ValueError('Laptop clock changed while measuring station time')
        probes.append((after - before, stamp - (before + after) // 2))

    # The shortest trip is least affected by queueing on the link.
    round_trip, offset = min(probes)
    if round_trip > 20_000_000:
        raise ValueError(f'Station clock round trip too slow ({round_trip / 1e6:.1f} ms)')
    return offset, round_trip


# END_CITATION [1]
