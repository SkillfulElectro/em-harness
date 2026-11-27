"""Pure-Python Git versioning for ~/.em-harness/ using dulwich."""

from em_harness.versioning.git_store import CommitRecord, DulwichConfigStore

__all__ = ["CommitRecord", "DulwichConfigStore"]
