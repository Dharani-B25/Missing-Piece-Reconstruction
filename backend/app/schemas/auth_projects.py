"""Pydantic schemas for authentication, user roles, projects, and retention management."""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: str
    username: str
    role: str


class LoginResponse(BaseModel):
    token: str
    user: UserOut


class CreateRestorerRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=10, max_length=128)


class ProjectCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)


class ProjectOut(BaseModel):
    id: str
    owner_id: str
    title: str
    description: str
    primary_image_id: Optional[str] = None
    preferred_reconstruction_id: Optional[str] = None
    reconstruction_count: int = 0
    created_at: str
    updated_at: str


class RetentionCleanupResponse(BaseModel):
    retention_days: int
    deleted_projects: int
    deleted_orphan_images: int
    deleted_files: int
