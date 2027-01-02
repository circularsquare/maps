"""Run a Windows program on a desktop of its own, so that nothing it opens, error boxes included, shows on Anita's screen.

    venv/Scripts/python.exe trainworld/tools/hidden_desktop.py <program.exe> [argument ...]     (desktop/trial.mjs)

Prints one JSON line per visible window the program or its children open ({"window": title, "pid": n}) and one when it
ends ({"exit": code}). What the program prints goes to stderr. Everything it started ends with this process, and this
process ends when its stdin closes, so the caller keeps a pipe open. With no desktop, nothing is started.
"""
import ctypes
import json
import msvcrt
import os
import subprocess
import sys
import threading
from ctypes import wintypes

import win_pin

GENERIC_ALL = 0x10000000
CREATE_UNICODE_ENVIRONMENT = 0x0400
STARTF_USESTDHANDLES = 0x0100
WAIT_TIMEOUT = 0x0102

user32 = ctypes.WinDLL("user32", use_last_error=True)
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
WINDOW = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.CreateDesktopW.restype = wintypes.HANDLE
user32.CreateDesktopW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
user32.EnumDesktopWindows.argtypes = [wintypes.HANDLE, WINDOW, wintypes.LPARAM]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]


class Startup(ctypes.Structure):  # STARTUPINFOW
    _fields_ = [("cb", wintypes.DWORD), ("reserved", wintypes.LPWSTR), ("desktop", wintypes.LPWSTR), ("title", wintypes.LPWSTR),
                ("box", wintypes.DWORD * 7), ("flags", wintypes.DWORD), ("show", wintypes.WORD), ("reserved2_size", wintypes.WORD),
                ("reserved2", ctypes.c_void_p), ("stdin", wintypes.HANDLE), ("stdout", wintypes.HANDLE), ("stderr", wintypes.HANDLE)]


class Started(ctypes.Structure):  # PROCESS_INFORMATION
    _fields_ = [("process", wintypes.HANDLE), ("thread", wintypes.HANDLE), ("pid", wintypes.DWORD), ("tid", wintypes.DWORD)]


k32.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD,
                               ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(Startup), ctypes.POINTER(Started)]


def say(**what):
    print(json.dumps(what), flush=True)


def visible(desktop):
    """{window handle: (title, pid)} of the windows showing on `desktop`."""
    found = {}

    @WINDOW
    def each(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            title, pid = ctypes.create_unicode_buffer(300), wintypes.DWORD()
            user32.GetWindowTextW(hwnd, title, 300)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            found[hwnd] = (title.value, pid.value)
        return True
    user32.EnumDesktopWindows(desktop, each, 0)
    return found


def until_caller_ends():
    while sys.stdin.buffer.read(1):
        pass
    os._exit(1)


def main(argv):
    name = f"tw-hidden-{os.getpid()}"
    desktop = user32.CreateDesktopW(name, None, None, 0, GENERIC_ALL, None)
    if not desktop:
        sys.exit(f"no hidden desktop ({ctypes.get_last_error()}): nothing was started")
    win_pin.tie()
    if not win_pin._JOB:
        sys.exit("its processes could not be tied to this one: nothing was started")
    threading.Thread(target=until_caller_ends, daemon=True).start()
    out = msvcrt.get_osfhandle(2)
    os.set_handle_inheritable(out, True)
    startup = Startup(cb=ctypes.sizeof(Startup), desktop=name, flags=STARTF_USESTDHANDLES, stdout=out, stderr=out)
    new = Started()
    command = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
    if not k32.CreateProcessW(argv[0], command, None, None, True, subprocess.CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, None, None,
                              ctypes.byref(startup), ctypes.byref(new)):
        sys.exit(f"{argv[0]} did not start ({ctypes.get_last_error()})")
    told = set()
    while True:
        ended = k32.WaitForSingleObject(new.process, 200) != WAIT_TIMEOUT
        for hwnd, (title, pid) in visible(desktop).items():
            if hwnd not in told:
                told.add(hwnd)
                say(window=title, pid=pid)
        if ended:
            break
    code = wintypes.DWORD()
    k32.GetExitCodeProcess(new.process, ctypes.byref(code))
    say(exit=code.value)
    os._exit(0)  # Python's own way out trips over the thread reading stdin


if __name__ == "__main__":
    main(sys.argv[1:])
