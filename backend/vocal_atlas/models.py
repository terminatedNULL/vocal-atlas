"""Core data model. Every derived row names the model_version that produced it."""
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base

STARTER_CONTEXTS = [
    "feeding",
    "play",
    "alarm",
    "separation",
    "reunion",
    "aggression",
    "resting",
]


def now():
    return datetime.utcnow()


class Project(Base):
    __tablename__ = "project"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    species: Mapped[str] = mapped_column(String(200))
    setting: Mapped[str] = mapped_column(String(50), default="field")  # aquarium|field|home|underwater|zoo
    freq_min_hz: Mapped[float] = mapped_column(Float, default=500.0)
    freq_max_hz: Mapped[float] = mapped_column(Float, default=12000.0)
    individuals: Mapped[list] = mapped_column(JSON, default=list)
    contexts: Mapped[list] = mapped_column(JSON, default=lambda: list(STARTER_CONTEXTS))
    encoder: Mapped[str] = mapped_column(String(50), default="mel")
    detector: Mapped[str] = mapped_column(String(50), default="energy")
    # Tunables: context window, bout gap, retrain cadence, detector sensitivity ...
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    # Held-out sessions for every model comparison (fixed once chosen).
    heldout_video_ids: Mapped[list] = mapped_column(JSON, default=list)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    videos = relationship("Video", back_populates="project", cascade="all, delete-orphan")

    def param(self, key, default):
        return (self.params or {}).get(key, default)


class Video(Base):
    __tablename__ = "video"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(500))
    storage_key: Mapped[str] = mapped_column(String(500))
    audio_override_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    audio_override_offset_s: Mapped[float] = mapped_column(Float, default=0.0)
    has_video: Mapped[bool] = mapped_column(Boolean, default=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Sidecar metadata: recorded_at, location, camera, on_screen individuals, notes ...
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    probe: Mapped[dict] = mapped_column(JSON, default=dict)
    warnings: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(30), default="uploaded")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    project = relationship("Project", back_populates="videos")
    segments = relationship("AudioSegment", cascade="all, delete-orphan")


class AudioSegment(Base):
    """One extracted audio channel of a video, at its original sample rate."""

    __tablename__ = "audio_segment"
    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("video.id", ondelete="CASCADE"), index=True)
    channel: Mapped[int] = mapped_column(Integer, default=0)
    storage_key: Mapped[str] = mapped_column(String(500))
    sample_rate: Mapped[int] = mapped_column(Integer)
    start_s: Mapped[float] = mapped_column(Float, default=0.0)
    duration_s: Mapped[float] = mapped_column(Float)
    codec: Mapped[str | None] = mapped_column(String(50), nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_version"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(30))  # detector|encoder|clustering|context_head|sequence
    name: Mapped[str] = mapped_column(String(100))
    version: Mapped[int] = mapped_column(Integer, default=1)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Call(Base):
    __tablename__ = "call"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("video.id", ondelete="CASCADE"), index=True)
    segment_id: Mapped[int | None] = mapped_column(ForeignKey("audio_segment.id", ondelete="CASCADE"))
    onset_s: Mapped[float] = mapped_column(Float)
    offset_s: Mapped[float] = mapped_column(Float)
    freq_low_hz: Mapped[float] = mapped_column(Float)
    freq_high_hz: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    low_confidence: Mapped[bool] = mapped_column(Boolean, default=False)
    individual: Mapped[str | None] = mapped_column(String(100), nullable=True)
    caller_known: Mapped[bool] = mapped_column(Boolean, default=False)
    detector_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_version.id"))
    # Cluster of the latest clustering run (denormalised for fast reads); -1 = unassigned/noise.
    cluster_label: Mapped[int] = mapped_column(Integer, default=-1)
    map_x: Mapped[float | None] = mapped_column(Float, nullable=True)
    map_y: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Ground truth for imported/synthetic annotated data (evaluation only, never used in training).
    true_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    __table_args__ = (Index("ix_call_video_onset", "video_id", "onset_s"),)


class Embedding(Base):
    __tablename__ = "embedding"
    id: Mapped[int] = mapped_column(primary_key=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("call.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_version.id"), index=True)
    vector = mapped_column(Vector())
    __table_args__ = (UniqueConstraint("call_id", "model_version_id"),)


class ClusteringRun(Base):
    __tablename__ = "clustering_run"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_version.id"))
    encoder_version_id: Mapped[int] = mapped_column(ForeignKey("model_version.id"))
    n_calls: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Cluster(Base):
    __tablename__ = "cluster"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("clustering_run.id", ondelete="CASCADE"), index=True)
    label: Mapped[int] = mapped_column(Integer)
    size: Mapped[int] = mapped_column(Integer)
    stability: Mapped[float | None] = mapped_column(Float, nullable=True)
    medoid_call_id: Mapped[int | None] = mapped_column(ForeignKey("call.id", ondelete="SET NULL"))
    centroid: Mapped[list] = mapped_column(JSON, default=list)
    name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confounds: Mapped[list] = mapped_column(JSON, default=list)


class ClusterMembership(Base):
    __tablename__ = "cluster_membership"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("clustering_run.id", ondelete="CASCADE"), index=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("call.id", ondelete="CASCADE"), index=True)
    label: Mapped[int] = mapped_column(Integer)
    probability: Mapped[float] = mapped_column(Float, default=1.0)
    incremental: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (UniqueConstraint("run_id", "call_id"),)


class ContextLabel(Base):
    __tablename__ = "context_label"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("video.id", ondelete="CASCADE"), index=True)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    label: Mapped[str] = mapped_column(String(100))
    source: Mapped[str] = mapped_column(String(20), default="human")  # human|vlm|pose
    labeler: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    accepted: Mapped[bool | None] = mapped_column(Boolean, nullable=True)  # for vlm/pose suggestions
    call_id: Mapped[int | None] = mapped_column(ForeignKey("call.id", ondelete="SET NULL"), nullable=True)
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_version.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class ReferenceCall(Base):
    """Hand-labelled call boxes used to measure detection precision / recall."""

    __tablename__ = "reference_call"
    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("video.id", ondelete="CASCADE"), index=True)
    onset_s: Mapped[float] = mapped_column(Float)
    offset_s: Mapped[float] = mapped_column(Float)
    call_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    individual: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # The span of the video that was exhaustively annotated (same for all rows of a sample).
    sample_start_s: Mapped[float] = mapped_column(Float)
    sample_end_s: Mapped[float] = mapped_column(Float)


class Prediction(Base):
    __tablename__ = "prediction"
    id: Mapped[int] = mapped_column(primary_key=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("call.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_version.id"), index=True)
    probs: Mapped[dict] = mapped_column(JSON)  # context -> probability
    top_context: Mapped[str] = mapped_column(String(100))
    top_prob: Mapped[float] = mapped_column(Float)
    entropy: Mapped[float] = mapped_column(Float)
    # Disagreement between bootstrap heads (BALD-style mutual information): what the model does not
    # know yet, as opposed to entropy, which also counts calls that are ambiguous by nature.
    epistemic: Mapped[float] = mapped_column(Float, default=0.0)
    __table_args__ = (UniqueConstraint("call_id", "model_version_id"),)


class Job(Base):
    __tablename__ = "job"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[int | None] = mapped_column(ForeignKey("video.id", ondelete="CASCADE"), nullable=True)
    stage: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued|running|done|failed|skipped
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    counts: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    rq_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Upload(Base):
    """Resumable chunked upload in progress."""

    __tablename__ = "upload"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(500))
    size: Mapped[int] = mapped_column(Integer)
    received: Mapped[int] = mapped_column(Integer, default=0)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    kind: Mapped[str] = mapped_column(String(20), default="video")  # video|audio_attachment
    target_video_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    done: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ShareToken(Base):
    __tablename__ = "share_token"
    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
