"""Alpha Forge — find, repair and shortlist WorldQuant BRAIN alphas; you approve every submission."""

import argparse
import logging
import os
import sys
from pathlib import Path

PORT = 8765
AGENT = Path.home() / "Library/LaunchAgents/com.alphaforge.engine.plist"


def main() -> None:
    p = argparse.ArgumentParser(prog="alphaforge")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="run the engine and dashboard (http://127.0.0.1:%d)" % PORT)
    sub.add_parser("import", help="import AlphaHarness history (read-only)")
    sub.add_parser("install-agent", help="start Alpha Forge automatically at login")
    sub.add_parser("uninstall-agent", help="stop starting at login")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.cmd == "import":
        from .importer import import_harness
        from .store import Store
        print(import_harness(Store()))
    elif args.cmd == "install-agent":
        _install_agent()
    elif args.cmd == "uninstall-agent":
        os.system(f"launchctl bootout gui/{os.getuid()} '{AGENT}' 2>/dev/null")
        AGENT.unlink(missing_ok=True)
        print("Removed the login agent.")
    else:
        import uvicorn
        from .web import create_app
        print(f"Alpha Forge → http://127.0.0.1:{PORT}")
        uvicorn.run(create_app(), host="127.0.0.1", port=PORT, log_level="warning")


def _install_agent() -> None:
    exe = Path(sys.executable).parent / "alphaforge"
    logs = Path.home() / ".alphaforge" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    AGENT.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.alphaforge.engine</string>
  <key>ProgramArguments</key><array><string>{exe}</string><string>serve</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ProcessType</key><string>Background</string>
  <key>LowPriorityIO</key><true/>
  <key>Nice</key><integer>5</integer>
  <key>StandardOutPath</key><string>{logs}/engine.log</string>
  <key>StandardErrorPath</key><string>{logs}/engine.log</string>
</dict></plist>
""")
    os.system(f"launchctl bootout gui/{os.getuid()} '{AGENT}' 2>/dev/null; launchctl bootstrap gui/{os.getuid()} '{AGENT}'")
    print(f"Alpha Forge will now start at login. Dashboard: http://127.0.0.1:{PORT}")
