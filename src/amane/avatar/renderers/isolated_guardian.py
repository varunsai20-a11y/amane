"""Linux renderer group guardian, independent of assistant and Qt event loops."""
import os
import signal
import subprocess
import sys
import time


def main():
    expected_parent = int(os.environ['AMANE_RENDERER_PARENT'])
    if os.getpgrp() != os.getpid():
        raise RuntimeError('Guardian requires an exclusive process group')
    if os.getppid() != expected_parent:
        return 1
    fd = int(os.environ['AMANE_RENDERER_FD'])
    try:
        child = subprocess.Popen(sys.argv[1:], pass_fds=(fd,), stdin=subprocess.DEVNULL)
        os.close(fd)
        # getppid changes on parent death, even if its original PID is reused.
        while os.getppid() == expected_parent and child.poll() is None:
            time.sleep(0.1)
        if os.getppid() == expected_parent:
            # The live supervisor reaps this leader only after group cleanup.
            return child.returncode
    except BaseException:
        os.killpg(os.getpid(), signal.SIGKILL)
        raise
    finally:
        # This guardian is the unreaped group leader: its group ID cannot recycle.
        if os.getppid() != expected_parent:
            os.killpg(os.getpid(), signal.SIGKILL)
    return 0


if __name__ == '__main__':
    sys.exit(main())
