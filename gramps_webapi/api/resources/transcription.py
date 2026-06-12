"""Audio/video transcription endpoint."""

import os
import tempfile

from flask import request
from flask_jwt_extended import get_jwt_identity
from marshmallow import Schema
from webargs import fields

from ..util import (
    get_tree_from_jwt_or_fail,
    abort_with_message,
    check_quota_ai,
    update_usage_ai,
)
from ..blueprint import api_blueprint
from ..tasks import AsyncResult, make_task_response, process_transcription, run_task
from . import ProtectedResource
from .schemas import TranscriptionResponseSchema
from ...auth.const import PERM_USE_CHAT
from ..auth import require_permissions


class TranscriptionBodyArgs(Schema):
    """Body arguments for POST /media/transcribe."""

    language = fields.Str(
        required=False,
        load_default=None,
        metadata={
            "description": "Optional language code (e.g., 'en', 'ru', 'de')."
        },
    )


class TranscriptionQueryArgs(Schema):
    """Query arguments for POST /media/transcribe."""

    background = fields.Boolean(
        load_default=False,
        metadata={
            "description": "If true, process in background and return HTTP 202."
        },
    )


class TranscriptionResource(ProtectedResource):
    """Audio/video transcription resource."""

    @api_blueprint.response(200, TranscriptionResponseSchema())
    @api_blueprint.arguments(TranscriptionBodyArgs, location="form")
    @api_blueprint.arguments(TranscriptionQueryArgs, location="query")
    def post(self, args_json, args_query):
        """Transcribe an audio or video file."""
        require_permissions({PERM_USE_CHAT})
        check_quota_ai(requested=1)
        tree = get_tree_from_jwt_or_fail()
        user_id = get_jwt_identity()

        if "file" not in request.files:
            abort_with_message(400, "No file provided")

        file = request.files["file"]
        if file.filename == "":
            abort_with_message(400, "No file selected")

        # Save uploaded file to temp location
        suffix = os.path.splitext(file.filename)[1] or ".mp3"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        try:
            if args_query["background"]:
                task = run_task(
                    process_transcription,
                    tree=tree,
                    user_id=user_id,
                    file_path=tmp_path,
                    filename=file.filename,
                    language=args_json.get("language"),
                )
                if isinstance(task, AsyncResult):
                    return make_task_response(task)
                update_usage_ai(new=1)
                return task, 200

            result = process_transcription(
                tree=tree,
                user_id=user_id,
                file_path=tmp_path,
                filename=file.filename,
                language=args_json.get("language"),
            )
            update_usage_ai(new=1)
            return result
        finally:
            # Clean up temp file
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
