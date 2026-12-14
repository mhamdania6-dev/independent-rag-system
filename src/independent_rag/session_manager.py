"""Isolated temporary session management for HYRAG."""

import re
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from src.independent_rag.vector_store import delete_session_namespace


SESSION_NAMESPACE_PREFIX = "hyrag-session-"
SESSION_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


class SessionManager:
    """Manage isolated HYRAG sessions and their temporary storage."""

    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root).resolve()
        self.data_dir = self.project_root / "data"
        self.upload_root = self.data_dir / "uploads"
        self.database_path = self.data_dir / "session_registry.sqlite3"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_root.mkdir(parents=True, exist_ok=True)

        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_database(self) -> None:
        """Create or migrate the persistent session registry."""

        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL UNIQUE,
                    upload_dir TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    last_activity TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    status TEXT NOT NULL DEFAULT 'active'
                )
                """
            )

            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(sessions)"
                ).fetchall()
            }

            if "tab_id" not in columns:
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN tab_id TEXT"
                )

            if "page_instance_id" not in columns:
                connection.execute(
                    """
                    ALTER TABLE sessions
                    ADD COLUMN page_instance_id TEXT
                    """
                )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_sessions_tab_status
                ON sessions (tab_id, status)
                """
            )

    @staticmethod
    def _validate_identifier(value: str, label: str) -> None:
        if (
            not isinstance(value, str)
            or not SESSION_ID_PATTERN.fullmatch(value)
        ):
            raise ValueError(f"Invalid HYRAG {label}.")

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        SessionManager._validate_identifier(
            session_id,
            "session ID",
        )

    @staticmethod
    def _validate_tab_id(tab_id: str) -> None:
        SessionManager._validate_identifier(
            tab_id,
            "browser tab ID",
        )

    @staticmethod
    def _validate_page_instance_id(page_instance_id: str) -> None:
        SessionManager._validate_identifier(
            page_instance_id,
            "page-instance ID",
        )

    def _insert_new_session(
        self,
        connection: sqlite3.Connection,
        tab_id: str | None = None,
        page_instance_id: str | None = None,
    ) -> dict[str, str]:
        """Create the upload directory and register a session."""

        session_id = uuid.uuid4().hex
        namespace = f"{SESSION_NAMESPACE_PREFIX}{session_id}"
        upload_dir = self.upload_root / session_id

        upload_dir.mkdir(parents=False, exist_ok=False)

        try:
            connection.execute(
                """
                INSERT INTO sessions (
                    session_id,
                    namespace,
                    upload_dir,
                    tab_id,
                    page_instance_id
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    namespace,
                    str(upload_dir),
                    tab_id,
                    page_instance_id,
                ),
            )
        except Exception:
            shutil.rmtree(upload_dir, ignore_errors=True)
            raise

        return {
            "session_id": session_id,
            "namespace": namespace,
            "upload_dir": str(upload_dir),
        }

    def create_session(
        self,
        tab_id: str | None = None,
        page_instance_id: str | None = None,
    ) -> dict[str, str]:
        """Create a new isolated session and its upload directory."""

        if tab_id is not None:
            self._validate_tab_id(tab_id)

        if page_instance_id is not None:
            self._validate_page_instance_id(page_instance_id)

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            return self._insert_new_session(
                connection,
                tab_id=tab_id,
                page_instance_id=page_instance_id,
            )

    def start_page_session(
        self,
        tab_id: str,
        page_instance_id: str,
        index,
    ) -> dict[str, str]:
        """
        Return the session for this page instance.

        A Streamlit rerun sends the same page-instance ID and reuses
        the session. A browser refresh creates a new page-instance ID,
        which creates a new session for that tab.

        The database lookup, previous-session transition, and new
        session registration run inside one immediate transaction.
        This prevents concurrent requests from creating multiple
        active sessions for the same tab.

        Previous sessions are cleaned up after the transaction.
        Failed cleanup remains registered as "ending" for retry.
        """

        self._validate_tab_id(tab_id)
        self._validate_page_instance_id(page_instance_id)

        previous_session_ids = []

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            existing_rows = connection.execute(
                """
                SELECT *
                FROM sessions
                WHERE tab_id = ? AND status = 'active'
                ORDER BY created_at
                """,
                (tab_id,),
            ).fetchall()

            existing_sessions = [
                dict(row)
                for row in existing_rows
            ]

            matching_session = next(
                (
                    session
                    for session in existing_sessions
                    if session["page_instance_id"] == page_instance_id
                ),
                None,
            )

            if matching_session is not None:
                connection.execute(
                    """
                    UPDATE sessions
                    SET last_activity = CURRENT_TIMESTAMP
                    WHERE session_id = ? AND status = 'active'
                    """,
                    (matching_session["session_id"],),
                )

                return {
                    "session_id": matching_session["session_id"],
                    "namespace": matching_session["namespace"],
                    "upload_dir": matching_session["upload_dir"],
                }

            previous_session_ids = [
                session["session_id"]
                for session in existing_sessions
            ]

            for previous_session_id in previous_session_ids:
                connection.execute(
                    """
                    UPDATE sessions
                    SET status = 'ending'
                    WHERE session_id = ? AND status = 'active'
                    """,
                    (previous_session_id,),
                )

            new_session = self._insert_new_session(
                connection,
                tab_id=tab_id,
                page_instance_id=page_instance_id,
            )

        # The new session is registered before remote cleanup begins.
        for previous_session_id in previous_session_ids:
            try:
                self.end_session(previous_session_id, index)
            except Exception:
                continue

        return new_session

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Return an active session belonging to the supplied ID."""

        self._validate_session_id(session_id)

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM sessions
                WHERE session_id = ? AND status = 'active'
                """,
                (session_id,),
            ).fetchone()

        return dict(row) if row else None

    def touch_session(self, session_id: str) -> bool:
        """Update activity for an active session."""

        self._validate_session_id(session_id)

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE sessions
                SET last_activity = CURRENT_TIMESTAMP
                WHERE session_id = ? AND status = 'active'
                """,
                (session_id,),
            )

        return cursor.rowcount == 1

    def _get_registered_session(
        self,
        session_id: str,
    ) -> dict[str, Any] | None:
        """Return a registered session regardless of its status."""

        self._validate_session_id(session_id)

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()

        return dict(row) if row else None

    def _safe_upload_directory(
        self,
        session: dict[str, Any],
    ) -> Path:
        """
        Verify the registered upload directory without following
        a symlink at the data, uploads, or session-directory level.
        """

        self._validate_session_id(session["session_id"])

        # Check the original paths before resolving them.
        if self.data_dir.is_symlink():
            raise ValueError("Session data directory cannot be a symlink.")

        if self.upload_root.is_symlink():
            raise ValueError("Session upload root cannot be a symlink.")

        expected = self.upload_root / session["session_id"]
        registered = Path(session["upload_dir"])

        if expected.is_symlink():
            raise ValueError(
                "Session upload directory cannot be a symlink."
            )

        if registered.is_symlink():
            raise ValueError(
                "Registered upload directory cannot be a symlink."
            )

        # Compare normalized absolute paths only after symlink checks.
        expected_absolute = expected.absolute()
        registered_absolute = registered.absolute()
        upload_root_absolute = self.upload_root.absolute()

        if registered_absolute != expected_absolute:
            raise ValueError(
                "Session upload directory ownership mismatch."
            )

        if expected_absolute.parent != upload_root_absolute:
            raise ValueError("Unsafe session upload directory.")

        # Confirm the resolved parent is still the expected upload root.
        if expected_absolute.resolve().parent != upload_root_absolute.resolve():
            raise ValueError("Resolved session directory is outside upload root.")

        return expected_absolute

    def end_session(self, session_id: str, index) -> bool:
        """
        Delete one session's Pinecone namespace and local uploads.

        A failed cleanup remains registered with status 'ending'
        so it can be retried. Shared namespaces are never accepted.
        """

        session = self._get_registered_session(session_id)

        if session is None:
            return False

        if session["status"] == "ended":
            return True

        expected_namespace = (
            f"{SESSION_NAMESPACE_PREFIX}{session_id}"
        )

        if session["namespace"] != expected_namespace:
            raise ValueError(
                "Session namespace ownership mismatch."
            )

        upload_dir = self._safe_upload_directory(session)

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE sessions
                SET status = 'ending'
                WHERE session_id = ?
                """,
                (session_id,),
            )

        # Delete only this registered session's vectors.
        # This function validates the exact session namespace and
        # verifies that its vectors have disappeared.
        delete_session_namespace(
            index,
            session["namespace"],
        )

        # Remove only this session's verified local upload directory.
        if upload_dir.is_symlink():
            raise ValueError(
                "Session upload directory became a symlink."
            )

        if upload_dir.exists():
            shutil.rmtree(upload_dir)

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE sessions
                SET status = 'ended'
                WHERE session_id = ?
                """,
                (session_id,),
            )

        return True

    def get_pending_cleanup(self) -> list[str]:
        """Return sessions whose cleanup did not finish."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT session_id
                FROM sessions
                WHERE status = 'ending'
                ORDER BY created_at
                """
            ).fetchall()

        return [
            row["session_id"]
            for row in rows
        ]

    def retry_pending_cleanup(self, index) -> dict[str, bool]:
        """Retry incomplete cleanup without touching other sessions."""

        results = {}

        for session_id in self.get_pending_cleanup():
            try:
                results[session_id] = self.end_session(
                    session_id,
                    index,
                )
            except Exception:
                results[session_id] = False

        return results
