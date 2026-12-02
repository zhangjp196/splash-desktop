import signal


def keep_stop_signals(test, stop_signals):
    """Restore the process's signal handlers and mask after a test."""
    for number in stop_signals:
        test.addCleanup(signal.signal, number, signal.getsignal(number))
    test.addCleanup(
        signal.pthread_sigmask,
        signal.SIG_SETMASK,
        signal.pthread_sigmask(signal.SIG_BLOCK, ()),
    )
