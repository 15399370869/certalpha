"""Machine-readable result of one chat prescreen invocation."""
from dataclasses import asdict, dataclass


EVALUATED = frozenset({"success", "rejected", "needs_revision"})


@dataclass(frozen=True)
class ExperimentArtifact:
    path: str
    sha256: str


@dataclass(frozen=True)
class MineFactorReceipt:
    execution_status: str
    evaluation_result: str
    run_id: str | None
    artifacts: tuple[ExperimentArtifact, ...]
    message: str

    @classmethod
    def incomplete(cls, message, run_id=None):
        return cls("failed" if run_id else "not_executed", "not_evaluated", run_id, (), message)

    def record(self):
        return dict(execution_status=self.execution_status, evaluation_result=self.evaluation_result,
                    run_id=self.run_id, artifacts=[asdict(a) for a in self.artifacts])
