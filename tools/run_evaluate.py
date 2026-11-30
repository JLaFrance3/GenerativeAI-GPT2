"""Run the course evaluate.py on Windows (it also works on Mac/Linux).

evaluate.py imports the Unix-only `resource` module to report peak memory, so it
crashes on Windows. This wrapper adds a small stand-in for `resource` and then runs
the course file unchanged. It also turns on UTF-8 mode, because the data files
are UTF-8 and Windows defaults to another encoding.

Usage (same arguments as evaluate.py):
    python tools/run_evaluate.py submission --n 100
    python tools/run_evaluate.py submission                 # 500 questions, like the grader
    python tools/run_evaluate.py submission --data-dir PATH # if the course files are elsewhere
"""
import os
import runpy
import subprocess
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_data_dir(argv):
    if '--data-dir' in argv:
        i = argv.index('--data-dir')
        path = argv[i + 1]
        del argv[i:i + 2]
        return path
    for path in (os.path.join(REPO, 'data'), os.path.join(REPO, '..', 'final_project_data')):
        if os.path.exists(os.path.join(path, 'evaluate.py')):
            return os.path.abspath(path)
    sys.exit('Could not find evaluate.py. Put the course files in data/ or pass --data-dir.')


def fake_resource():
    """Stand-in for the `resource` module: getrusage().ru_maxrss in KB, like Linux."""
    mod = types.ModuleType('resource')
    mod.RUSAGE_SELF = 0

    def getrusage(_who):
        peak = 0
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                            ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                            ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                            ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL('kernel32')
            psapi = ctypes.WinDLL('psapi')
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                peak = pmc.PeakWorkingSetSize // 1024
        return types.SimpleNamespace(ru_maxrss=peak)

    mod.getrusage = getrusage
    return mod


def main():
    if not sys.flags.utf8_mode:   # restart ourselves in UTF-8 mode
        sys.exit(subprocess.call([sys.executable, '-X', 'utf8'] + sys.argv))
    argv = sys.argv[1:]
    data_dir = find_data_dir(argv)
    try:
        import resource  # noqa: F401  (exists on Mac/Linux)
    except ImportError:
        sys.modules['resource'] = fake_resource()
    script = os.path.join(data_dir, 'evaluate.py')
    sys.argv = [script] + argv
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
