import os, json, subprocess, logging
from pathlib import Path
from typing import Optional
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Coding.Scaffolder")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))
os.makedirs(PROJECTS_DIR, exist_ok=True)

FRAMEWORKS = {
    "react": {
        "dirs": ["src", "public", "src/components", "src/pages"],
        "files": {
            "package.json": json.dumps({
                "name": "friday-app", "version": "1.0.0", "private": True,
                "scripts": {"dev": "vite", "build": "vite build", "preview": "vite preview"},
                "dependencies": {"react": "^19.0.0", "react-dom": "^19.0.0"},
                "devDependencies": {"@vitejs/plugin-react": "^4.0.0", "vite": "^6.0.0"},
            }, indent=2),
            "vite.config.js": "import { defineConfig } from 'vite';\nimport react from '@vitejs/plugin-react';\nexport default defineConfig({ plugins: [react()] });\n",
            "index.html": '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FRIDAY App</title></head><body><div id="root"></div><script type="module" src="/src/main.jsx"></script></body></html>\n',
            "src/main.jsx": "import React from 'react';\nimport ReactDOM from 'react-dom/client';\nimport App from './App';\nReactDOM.createRoot(document.getElementById('root')).render(<React.StrictMode><App /></React.StrictMode>);\n",
            "src/App.jsx": "import React from 'react';\nexport default function App() {\n  return (\n    <div style={{padding:'2rem',fontFamily:'sans-serif',background:'#0a0a0f',color:'#e0e0e0',minHeight:'100vh'}}>\n      <h1 style={{background:'linear-gradient(135deg,#7b2ff7,#ff6fd8)',WebkitBackgroundClip:'text',WebkitTextFillColor:'transparent'}}>FRIDAY App</h1>\n      <p>Built by FRIDAY 2030</p>\n    </div>\n  );\n}\n",
            "src/App.css": "body{margin:0;background:#0a0a0f;color:#e0e0e0;font-family:'Inter',sans-serif;}\n",
        },
        "post_create": "npm install",
    },
    "flask": {
        "dirs": ["templates", "static"],
        "files": {
            "requirements.txt": "flask\n",
            "app.py": "from flask import Flask\napp = Flask(__name__)\n@app.route('/')\ndef home():\n    return '<h1>FRIDAY Flask App</h1><p>Built by FRIDAY 2030</p>'\nif __name__ == '__main__':\n    app.run(debug=True, port=8080)\n",
        },
        "post_create": "pip install -r requirements.txt",
    },
    "python-cli": {
        "dirs": [],
        "files": {
            "main.py": "def main():\n    print('FRIDAY 2030 — CLI App')\n\nif __name__ == '__main__':\n    main()\n",
        },
        "post_create": None,
    },
    "game-pygame": {
        "dirs": ["assets", "src"],
        "files": {
            "requirements.txt": "pygame\n",
            "main.py": "import pygame\npygame.init()\nscreen = pygame.display.set_mode((800,600))\npygame.display.set_caption('FRIDAY Game')\nclock = pygame.time.Clock()\nrunning = True\nwhile running:\n    for event in pygame.event.get():\n        if event.type == pygame.QUIT:\n            running = False\n    screen.fill((10,10,15))\n    pygame.display.flip()\n    clock.tick(60)\npygame.quit()\n",
        },
        "post_create": "pip install -r requirements.txt",
    },
}


@tool
def scaffold_project(name: str, framework: str = "react", description: str = "") -> str:
    """Create a new project directory with boilerplate for a given framework.
    Supported frameworks: react, flask, python-cli, game-pygame"""
    base = Path(PROJECTS_DIR) / name
    cfg = FRAMEWORKS.get(framework)
    if not cfg:
        return f"ERROR: Unsupported framework '{framework}'. Supported: {', '.join(FRAMEWORKS.keys())}"
    try:
        existed = base.exists()
        for d in cfg["dirs"]:
            (base / d).mkdir(parents=True, exist_ok=True)
        created = []
        skipped = []
        for file, content in cfg["files"].items():
            fp = base / file
            if not fp.exists():
                fp.write_text(content, encoding="utf-8")
                created.append(file)
            else:
                skipped.append(file)
        lines = []
        if existed:
            lines.append(f"OK: Project '{name}' already existed — added {len(created)} missing files")
        else:
            lines.append(f"OK: Project '{name}' scaffolded ({framework}) at {base}")
        for f in created:
            lines.append(f"  Created: {f}")
        for f in skipped:
            lines.append(f"  Skipped (exists): {f}")
        post = cfg.get("post_create")
        if post and not existed:
            try:
                lines.append(f"Running: {post}...")
                result = subprocess.run(post.split(), cwd=str(base), capture_output=True, text=True, timeout=120)
                if result.returncode == 0:
                    lines.append(f"  OK: {post}")
                else:
                    lines.append(f"  WARN: {post} failed: {result.stderr[:200]}")
            except FileNotFoundError:
                lines.append(f"  WARN: Command not found for '{post}' (not installed)")
            except Exception as e:
                lines.append(f"  WARN: {post} error: {e}")
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {e}"


SCAFFOLD_TOOLS = [scaffold_project]
