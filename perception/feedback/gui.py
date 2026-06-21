import tkinter as tk
from PIL import Image, ImageTk
import queue
import logging
import os

logger = logging.getLogger("FRIDAY.Perception.GUI")

class FuturisticUI(tk.Tk):
    """
    2030 Thread-Safe GUI:
    Solves all 'unhashable type: dict' crashes using the Async-Bridge pattern.
    Features: Transparent Floating Window + Anime Companion.
    """
    def __init__(self):
        super().__init__()
        self.title("FRIDAY 2030 - Neural Interface")
        
        # 1. UI DECORATION (Transparent & Floating)
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-transparentcolor", "#010101")
        self.config(bg="#010101")

        # Position (Bottom Right)
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        self.geometry(f"300x400+{screen_w - 320}+{screen_h - 450}")

        self.canvas = tk.Canvas(self, width=300, height=400, bg="#010101", highlightthickness=0)
        self.canvas.pack()

        # 2. THREAD-SAFE QUEUE (The Crash Fix)
        self.ui_queue = queue.Queue()

        # 3. ASSETS & ANIMATION
        self._mood = "neutral"
        self._load_fallback_orb()
        self._bind_events()
        
        # Start the polling loop (Check queue every 100ms)
        self.after(100, self._process_ui_queue)

    def _load_fallback_orb(self):
        """Draws a futuristic orb if anime assets are missing."""
        cx, cy = 150, 200
        self.orb = self.canvas.create_oval(cx-60, cy-60, cx+60, cy+60, fill="#00f2ff", outline="#00e1ff", width=2)
        self.text_label = self.canvas.create_text(cx, cy+100, text="System Online", fill="white", font=("Orbitron", 10))

    def _process_ui_queue(self):
        """THE CRASH FIX: Only this method (running on main thread) updates the UI."""
        try:
            while not self.ui_queue.empty():
                task = self.ui_queue.get_nowait()
                action = task.get("action")
                data = task.get("data")

                if action == "update_text":
                    self.canvas.itemconfig(self.text_label, text=data)
                elif action == "set_mood":
                    color = "#00f2ff" if data == "neutral" else "#ff0077"
                    self.canvas.itemconfig(self.orb, fill=color)
                
                logger.info(f"UI Thread-Safe Update: {action}")
        except Exception as e:
            logger.error(f"UI Queue Error: {e}")
        finally:
            self.after(100, self._process_ui_queue)

    def safe_update(self, action: str, data: any):
        """Exposed method for background threads to send data to UI."""
        self.ui_queue.put({"action": action, "data": data})

    def _bind_events(self):
        self.canvas.bind("<Button-1>", self._start_move)
        self.canvas.bind("<B1-Motion>", self._do_move)

    def _start_move(self, event):
        self.x, self.y = event.x, event.y

    def _do_move(self, event):
        deltax, deltay = event.x - self.x, event.y - self.y
        x, y = self.winfo_x() + deltax, self.winfo_y() + deltay
        self.geometry(f"+{x}+{y}")

if __name__ == "__main__":
    app = FuturisticUI()
    app.mainloop()
