# CertAlpha private snapshot

This private repository contains the current project source snapshot. Data and large research artifacts are stored as deduplicated content-addressed ZIP assets in the `private-backup-20261103-clean` release. `BACKUP_MANIFEST.json` records original paths, exact file hashes, archive hashes and exclusions. This is a development backup, not a new research certification.

Download: `gh release download private-backup-20261103-clean --repo 15399370869/certalpha --dir backup-assets`

Restore: `python RESTORE_BACKUP.py backup-assets restored-project`

The destination must not exist. Restoration verifies archive and file SHA-256 hashes and reconstructs every recorded path. Code files come from this Git checkout; large files come from release assets. Virtual environments, dependency caches, credentials and active locks are excluded. Source data remains subject to its original institutional/vendor licenses; keep the repository private. Original local Git history is preserved at the source project and is not uploaded as part of this current snapshot. See the manifest for exact scope.
