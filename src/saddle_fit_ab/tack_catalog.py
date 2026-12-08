"""SQLite WAL catalog persistence, CAS version control, and atomic JSON bundle writer."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any


class TackPersistenceFailure(IOError):
    """Raised on unrecoverable catalog export or I/O path violations."""


class OptimisticRevisionConflict(RuntimeError):
    """Raised when version_seq CAS check rejects a stale manifest or circuit commit."""


class TackSqliteRepo:
    """Persistent WAL repository for saddle experiment manifests, journals, and memo entries."""

    def __init__(self, catalog_file: str | Path) -> None:
        self.catalog_path = Path(catalog_file)
        self.fallback_active = False
        self.fallback_diagnostic = ""
        self._ram_manifests: dict[str, dict[str, Any]] = {}
        self._ram_circuits: dict[str, dict[str, Any]] = {}
        self._ram_journal: list[dict[str, Any]] = []
        self._ram_memos: dict[str, dict[str, Any]] = {}
        self._initialize_schema()

    def _open_conn(self) -> sqlite3.Connection:
        handle = sqlite3.connect(str(self.catalog_path), timeout=6.0, isolation_level=None)
        handle.row_factory = sqlite3.Row
        return handle

    def _initialize_schema(self) -> None:
        try:
            parent_dir = self.catalog_path.parent
            if str(parent_dir) not in ("", "."):
                if parent_dir.exists() and not parent_dir.is_dir():
                    raise NotADirectoryError(f"Blocked parent file: {parent_dir}")
                parent_dir.mkdir(parents=True, exist_ok=True)
            conn = self._open_conn()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS saddle_manifest_versions (
                        manifest_slug TEXT PRIMARY KEY,
                        version_seq INTEGER NOT NULL,
                        valid_from_sec INTEGER NOT NULL,
                        valid_until_sec INTEGER NOT NULL,
                        cfg_sha256 TEXT NOT NULL,
                        spec_blob TEXT NOT NULL,
                        is_live INTEGER NOT NULL DEFAULT 1,
                        modified_epoch INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS rework_circuit_states (
                        layer_slug TEXT PRIMARY KEY,
                        version_seq INTEGER NOT NULL,
                        circuit_open INTEGER NOT NULL,
                        cfg_sha256 TEXT NOT NULL,
                        fallback_saddler TEXT NOT NULL,
                        diag_code TEXT NOT NULL,
                        rework_ratio REAL NOT NULL,
                        modified_epoch INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS fitting_journal_rows (
                        journal_uid TEXT PRIMARY KEY,
                        rider_horse_id TEXT NOT NULL,
                        manifest_slug TEXT NOT NULL,
                        cfg_sha256 TEXT NOT NULL,
                        verdict_json TEXT NOT NULL,
                        logged_epoch INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS plan_memo_entries (
                        memo_key TEXT PRIMARY KEY,
                        pipeline_stage TEXT NOT NULL,
                        cfg_sha256 TEXT NOT NULL,
                        input_fp TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL,
                        logged_epoch INTEGER NOT NULL
                    );
                    """
                )
            finally:
                conn.close()
        except (OSError, sqlite3.Error) as err:
            self.fallback_active = True
            self.fallback_diagnostic = f"CATALOG_DEGRADED:{type(err).__name__}:{err}"

    def save_manifest_cas(
        self,
        manifest_slug: str,
        version_seq: int,
        valid_from_sec: int,
        valid_until_sec: int,
        cfg_sha256: str,
        spec_dict: dict[str, Any],
        modified_epoch: int,
        prior_seq: int | None = None,
        is_live: bool = True,
    ) -> dict[str, Any]:
        """Insert or advance a manifest version only when optimistic version_seq matches."""
        row_obj = {
            "manifest_slug": manifest_slug,
            "version_seq": version_seq,
            "valid_from_sec": valid_from_sec,
            "valid_until_sec": valid_until_sec,
            "cfg_sha256": cfg_sha256,
            "spec_dict": spec_dict,
            "is_live": bool(is_live),
            "modified_epoch": modified_epoch,
        }
        if self.fallback_active:
            existing = self._ram_manifests.get(manifest_slug)
            if existing is not None:
                if prior_seq is not None and existing["version_seq"] != prior_seq:
                    raise OptimisticRevisionConflict(
                        f"RAM manifest seq mismatch: expected {prior_seq}, got {existing['version_seq']}"
                    )
                if version_seq <= existing["version_seq"]:
                    raise OptimisticRevisionConflict(
                        f"RAM stale seq {version_seq} <= {existing['version_seq']}"
                    )
            self._ram_manifests[manifest_slug] = row_obj
            return row_obj

        blob = json.dumps(spec_dict, sort_keys=True, ensure_ascii=False)
        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur_row = conn.execute(
                    "SELECT version_seq FROM saddle_manifest_versions WHERE manifest_slug = ?",
                    (manifest_slug,),
                ).fetchone()
                if cur_row is None:
                    if prior_seq is not None and prior_seq != 0:
                        raise OptimisticRevisionConflict(
                            f"Manifest {manifest_slug} absent for prior_seq={prior_seq}"
                        )
                    conn.execute(
                        """
                        INSERT INTO saddle_manifest_versions (
                            manifest_slug, version_seq, valid_from_sec, valid_until_sec,
                            cfg_sha256, spec_blob, is_live, modified_epoch
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            manifest_slug,
                            version_seq,
                            valid_from_sec,
                            valid_until_sec,
                            cfg_sha256,
                            blob,
                            1 if is_live else 0,
                            modified_epoch,
                        ),
                    )
                else:
                    live_seq = int(cur_row["version_seq"])
                    if prior_seq is not None and live_seq != prior_seq:
                        raise OptimisticRevisionConflict(
                            f"Manifest {manifest_slug} prior_seq={prior_seq} != live={live_seq}"
                        )
                    if version_seq <= live_seq:
                        raise OptimisticRevisionConflict(
                            f"Cannot overwrite seq={live_seq} with stale seq={version_seq}"
                        )
                    res = conn.execute(
                        """
                        UPDATE saddle_manifest_versions
                        SET version_seq = ?, valid_from_sec = ?, valid_until_sec = ?,
                            cfg_sha256 = ?, spec_blob = ?, is_live = ?, modified_epoch = ?
                        WHERE manifest_slug = ? AND version_seq = ?
                        """,
                        (
                            version_seq,
                            valid_from_sec,
                            valid_until_sec,
                            cfg_sha256,
                            blob,
                            1 if is_live else 0,
                            modified_epoch,
                            manifest_slug,
                            live_seq,
                        ),
                    )
                    if res.rowcount != 1:
                        raise OptimisticRevisionConflict("Manifest CAS update lost race")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return row_obj

    def fetch_manifests(self, live_only: bool = False) -> list[dict[str, Any]]:
        if self.fallback_active:
            vals = list(self._ram_manifests.values())
            return [x for x in vals if not live_only or x["is_live"]]
        query = "SELECT * FROM saddle_manifest_versions"
        if live_only:
            query += " WHERE is_live = 1"
        query += " ORDER BY valid_from_sec ASC, manifest_slug ASC"
        conn = self._open_conn()
        try:
            rows = conn.execute(query).fetchall()
        finally:
            conn.close()
        return [
            {
                "manifest_slug": r["manifest_slug"],
                "version_seq": int(r["version_seq"]),
                "valid_from_sec": int(r["valid_from_sec"]),
                "valid_until_sec": int(r["valid_until_sec"]),
                "cfg_sha256": r["cfg_sha256"],
                "spec_dict": json.loads(r["spec_blob"]),
                "is_live": bool(r["is_live"]),
                "modified_epoch": int(r["modified_epoch"]),
            }
            for r in rows
        ]

    def save_circuit_cas(
        self,
        layer_slug: str,
        version_seq: int,
        circuit_open: bool,
        cfg_sha256: str,
        fallback_saddler: str,
        diag_code: str,
        rework_ratio: float,
        modified_epoch: int,
        prior_seq: int | None = None,
    ) -> dict[str, Any]:
        entry = {
            "layer_slug": layer_slug,
            "version_seq": version_seq,
            "circuit_open": bool(circuit_open),
            "cfg_sha256": cfg_sha256,
            "fallback_saddler": fallback_saddler,
            "diag_code": diag_code,
            "rework_ratio": float(rework_ratio),
            "modified_epoch": modified_epoch,
        }
        if self.fallback_active:
            cur = self._ram_circuits.get(layer_slug)
            if cur is not None:
                if prior_seq is not None and cur["version_seq"] != prior_seq:
                    raise OptimisticRevisionConflict(
                        f"Circuit prior_seq={prior_seq} != {cur['version_seq']}"
                    )
                if version_seq <= cur["version_seq"]:
                    raise OptimisticRevisionConflict(
                        f"Circuit stale seq {version_seq} <= {cur['version_seq']}"
                    )
            self._ram_circuits[layer_slug] = entry
            return entry

        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur_row = conn.execute(
                    "SELECT version_seq FROM rework_circuit_states WHERE layer_slug = ?",
                    (layer_slug,),
                ).fetchone()
                if cur_row is None:
                    if prior_seq is not None and prior_seq != 0:
                        raise OptimisticRevisionConflict(
                            f"Circuit {layer_slug} absent for prior_seq={prior_seq}"
                        )
                    conn.execute(
                        """
                        INSERT INTO rework_circuit_states (
                            layer_slug, version_seq, circuit_open, cfg_sha256,
                            fallback_saddler, diag_code, rework_ratio, modified_epoch
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            layer_slug,
                            version_seq,
                            1 if circuit_open else 0,
                            cfg_sha256,
                            fallback_saddler,
                            diag_code,
                            float(rework_ratio),
                            modified_epoch,
                        ),
                    )
                else:
                    live_seq = int(cur_row["version_seq"])
                    if prior_seq is not None and live_seq != prior_seq:
                        raise OptimisticRevisionConflict(
                            f"Circuit {layer_slug} expected seq={prior_seq}, live={live_seq}"
                        )
                    if version_seq <= live_seq:
                        raise OptimisticRevisionConflict(
                            f"Circuit stale seq {version_seq} <= {live_seq}"
                        )
                    res = conn.execute(
                        """
                        UPDATE rework_circuit_states
                        SET version_seq = ?, circuit_open = ?, cfg_sha256 = ?,
                            fallback_saddler = ?, diag_code = ?, rework_ratio = ?, modified_epoch = ?
                        WHERE layer_slug = ? AND version_seq = ?
                        """,
                        (
                            version_seq,
                            1 if circuit_open else 0,
                            cfg_sha256,
                            fallback_saddler,
                            diag_code,
                            float(rework_ratio),
                            modified_epoch,
                            layer_slug,
                            live_seq,
                        ),
                    )
                    if res.rowcount != 1:
                        raise OptimisticRevisionConflict("Circuit CAS lost concurrent write")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return entry

    def load_circuit(self, layer_slug: str) -> dict[str, Any] | None:
        if self.fallback_active:
            return self._ram_circuits.get(layer_slug)
        conn = self._open_conn()
        try:
            row = conn.execute(
                "SELECT * FROM rework_circuit_states WHERE layer_slug = ?", (layer_slug,)
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return {
            "layer_slug": row["layer_slug"],
            "version_seq": int(row["version_seq"]),
            "circuit_open": bool(row["circuit_open"]),
            "cfg_sha256": row["cfg_sha256"],
            "fallback_saddler": row["fallback_saddler"],
            "diag_code": row["diag_code"],
            "rework_ratio": float(row["rework_ratio"]),
            "modified_epoch": int(row["modified_epoch"]),
        }

    def append_journal(self, row: dict[str, Any]) -> None:
        if self.fallback_active:
            self._ram_journal.append(row)
            return
        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO fitting_journal_rows (
                        journal_uid, rider_horse_id, manifest_slug, cfg_sha256, verdict_json, logged_epoch
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["journal_uid"],
                        row["rider_horse_id"],
                        row["manifest_slug"],
                        row["cfg_sha256"],
                        json.dumps(row, sort_keys=True, ensure_ascii=False),
                        int(row["logged_epoch"]),
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def read_journal(self) -> list[dict[str, Any]]:
        if self.fallback_active:
            return list(self._ram_journal)
        conn = self._open_conn()
        try:
            rows = conn.execute(
                "SELECT verdict_json FROM fitting_journal_rows ORDER BY logged_epoch ASC, journal_uid ASC"
            ).fetchall()
        finally:
            conn.close()
        return [json.loads(r["verdict_json"]) for r in rows]

    def write_memo(
        self,
        memo_key: str,
        pipeline_stage: str,
        cfg_sha256: str,
        input_fp: str,
        snapshot: dict[str, Any],
        logged_epoch: int,
    ) -> None:
        if self.fallback_active:
            self._ram_memos[memo_key] = {
                "memo_key": memo_key,
                "pipeline_stage": pipeline_stage,
                "cfg_sha256": cfg_sha256,
                "input_fp": input_fp,
                "snapshot": snapshot,
                "logged_epoch": logged_epoch,
            }
            return
        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO plan_memo_entries (
                        memo_key, pipeline_stage, cfg_sha256, input_fp, snapshot_json, logged_epoch
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memo_key,
                        pipeline_stage,
                        cfg_sha256,
                        input_fp,
                        json.dumps(snapshot, sort_keys=True, ensure_ascii=False),
                        logged_epoch,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def read_memo(self, memo_key: str) -> dict[str, Any] | None:
        if self.fallback_active:
            return self._ram_memos.get(memo_key)
        conn = self._open_conn()
        try:
            row = conn.execute(
                "SELECT * FROM plan_memo_entries WHERE memo_key = ?", (memo_key,)
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return {
            "memo_key": row["memo_key"],
            "pipeline_stage": row["pipeline_stage"],
            "cfg_sha256": row["cfg_sha256"],
            "input_fp": row["input_fp"],
            "snapshot": json.loads(row["snapshot_json"]),
            "logged_epoch": int(row["logged_epoch"]),
        }

    def write_atomic_snapshot(self, dest_path: str | Path, doc: dict[str, Any]) -> Path:
        dest = Path(dest_path)
        if dest.parent.exists() and not dest.parent.is_dir():
            raise TackPersistenceFailure(f"Parent is not a directory: {dest.parent}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.with_name(f".{dest.name}.staging")
        staging.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(staging, dest)
        return dest
