"""Container entrypoint that ensures /data volume permissions before dropping to non-root user."""

from __future__ import annotations

import os


def main() -> None:
    db_path = os.getenv("DB", "/data/twig.db")
    data_dir = os.path.dirname(db_path) or "/data"
    os.makedirs(data_dir, exist_ok=True)

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        import pwd

        genie = pwd.getpwnam("genie")
        for root_dir, dirs, files in os.walk(data_dir):
            os.chown(root_dir, genie.pw_uid, genie.pw_gid)
            for name in dirs:
                os.chown(os.path.join(root_dir, name), genie.pw_uid, genie.pw_gid)
            for name in files:
                os.chown(os.path.join(root_dir, name), genie.pw_uid, genie.pw_gid)
        os.setgid(genie.pw_gid)
        os.setuid(genie.pw_uid)

    port = os.getenv("PORT", "8000")
    os.execvp(
        "uvicorn",
        ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", str(port)],
    )


if __name__ == "__main__":
    main()
