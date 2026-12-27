"""Route keys from the active simulation window to the replay launcher on X11."""

from pathlib import Path
import sys

try:
    from Xlib import X, XK, display, error
except ImportError:
    sys.path.append(str(Path.home() / ".local/share/robot-replays/keyboard"))
    from Xlib import X, XK, display, error


class ViewerKeys:
    def __init__(self, pid, callback, extra_keys=()):
        self.pid = pid
        self.callback = callback
        self.connection = display.Display()
        self.root = self.connection.screen().root
        self.pid_atom = self.connection.intern_atom("_NET_WM_PID")
        self.active_atom = self.connection.intern_atom("_NET_ACTIVE_WINDOW")
        self.keys = {
            self.connection.keysym_to_keycode(XK.string_to_keysym(key)): key
            for key in ("w", "a", "s", "d", "q", "e", "space", *extra_keys)
        }
        self.window = None
        self.held = set()
        self.wait_for_release = False

    def active_window(self):
        prop = self.root.get_full_property(self.active_atom, X.AnyPropertyType)
        if not prop or not prop.value[0]:
            return None
        window = self.connection.create_resource_object("window", prop.value[0])
        if window == self.window:
            return window
        try:
            owner = window.get_full_property(self.pid_atom, X.AnyPropertyType)
            if owner and owner.value[0] == self.pid:
                return window
        except error.BadWindow:
            pass
        return None

    def poll(self):
        window = self.active_window()
        if window != self.window:
            if self.window:
                self.window.ungrab_key(X.AnyKey, X.AnyModifier, onerror=error.CatchError())
                self.connection.ungrab_keyboard(X.CurrentTime)
                self.wait_for_release = False
                if self.held:
                    self.held.clear()
                    self.callback(set())
            self.window = window
            if window:
                for code in self.keys:
                    for locks in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):
                        window.grab_key(code, locks, False, X.GrabModeAsync, X.GrabModeAsync,
                                        onerror=error.CatchError())
            self.connection.flush()

        # X11 sends synthetic release/press pairs during auto-repeat.
        # Sample the held state after the event batch to avoid repeated resets.
        pressed = set()
        while self.connection.pending_events():
            event = self.connection.next_event()
            if event.type == X.KeyPress and event.window == window and event.detail in self.keys:
                pressed.add(self.keys[event.detail])
        if not window or not (pressed or self.held):
            return
        bitmap = self.connection.query_keymap()
        held = {key for code, key in self.keys.items() if (key in self.held or key in pressed) and bitmap[code // 8] & (1 << (code % 8))}
        reset_key = next((key for key in ("space","1","2","3")
                          if key in pressed and key not in self.held),None)
        if reset_key is not None:
            self.wait_for_release = True
            self.callback({reset_key})
        elif not self.wait_for_release and held != self.held:
            self.callback(held)
        if not held:
            self.wait_for_release = False
        self.held = held

    def close(self):
        self.connection.close()
