"""On-demand Gemini 4 Hydrogen planner and visual verifier."""

from __future__ import annotations

from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator


class PickDropAction(BaseModel):
    """Single item pick-and-drop action."""

    item_type: Literal["sugar_cube", "marshmallow", "rigid_object"] = Field(
        description=(
            "Gripper profile class: 'sugar_cube', 'marshmallow', or 'rigid_object' "
            "(for testing with non-food rigid items like a Lego brick, cube, or block)."
        )
    )
    pick_point: list[int] = Field(
        min_length=2,
        max_length=2,
        description="Normalized [y, x] (0-1000) center of the target item on the mat.",
    )
    pick_box: list[int] = Field(
        min_length=4,
        max_length=4,
        description="Normalized [ymin, xmin, ymax, xmax] (0-1000) tight bounding box around the target item.",
    )
    grasp_p1: list[int] = Field(
        min_length=2,
        max_length=2,
        description="Normalized [y, x] (0-1000) on one outer edge of the item's narrowest grasp axis.",
    )
    grasp_p2: list[int] = Field(
        min_length=2,
        max_length=2,
        description="Normalized [y, x] (0-1000) on the opposite outer edge of the narrowest grasp axis.",
    )
    estimated_height_mm: int = Field(
        ge=1,
        le=120,
        description="Estimated physical height of the target item above the mat in millimeters (e.g. 15 for mini marshmallow, 10 for Lego brick, 2 for coin).",
    )
    cup_point: list[int] = Field(
        min_length=2,
        max_length=2,
        description="Normalized [y, x] (0-1000) center of the cup opening.",
    )
    cup_box: list[int] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description=(
            "Optional normalized [ymin, xmin, ymax, xmax] (0-1000) bounding box enclosing the full "
            "cup rim, body, and handle so arm clearance can fence the cup footprint."
        ),
    )
    cup_height_mm: int | None = Field(
        default=None,
        ge=30,
        le=160,
        description=(
            "Estimated physical height of the target cup from the tabletop mat to its open top rim "
            "in millimeters (e.g. 78 for short mug/paper cup, 95 for standard mug, 120 for tall tumbler)."
        ),
    )
    bowl_box: list[int] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description=(
            "Optional normalized [ymin, xmin, ymax, xmax] (0-1000) bounding box enclosing the supply bowl "
            "ONLY when the target item sits inside a bowl or raised container; null/omit for loose mat items."
        ),
    )
    bowl_rim_height_mm: int | None = Field(
        default=None,
        ge=20,
        le=160,
        description=(
            "Estimated physical height of the supply bowl's open top rim above the tabletop mat in millimeters "
            "(ONLY when the target item sits inside a bowl; null/omit for loose mat items)."
        ),
    )
    item_center_z_mm: int | None = Field(
        default=None,
        ge=5,
        le=150,
        description=(
            "Estimated physical height of the 3D CENTER of the target item above the tabletop mat in millimeters "
            "(provide when picking from a bowl or stack, e.g. 60 near the top layer of an 85mm tall bowl or 20 near the bottom; "
            "null/omit for loose single-layer mat items)."
        ),
    )

    @field_validator("pick_point", "grasp_p1", "grasp_p2", "cup_point")
    @classmethod
    def _validate_normalized_point(cls, pts: list[int]) -> list[int]:
        y, x = pts
        if not (0 <= y <= 1000 and 0 <= x <= 1000):
            raise ValueError(f"Point {pts} must be in normalized [0, 1000] range.")
        return pts

    @field_validator("pick_box", "cup_box", "bowl_box")
    @classmethod
    def _validate_normalized_box(cls, box: list[int] | None) -> list[int] | None:
        if box is None:
            return None
        ymin, xmin, ymax, xmax = box
        if not (0 <= ymin <= ymax <= 1000 and 0 <= xmin <= xmax <= 1000):
            raise ValueError(f"Box {box} must satisfy 0 <= ymin <= ymax <= 1000 and 0 <= xmin <= xmax <= 1000.")
        return box


class PlanResponse(BaseModel):
    """Structured plan returned by Gemini 4 Hydrogen for a drink add-in request."""

    feasible: bool = Field(
        description="True only if both a cup and the requested item(s) are clearly visible."
    )
    actions: list[PickDropAction] = Field(
        description=(
            "REQUIRED ordered list of pick-and-drop actions. Must contain at least one PickDropAction "
            "whenever feasible=true (NEVER return feasible=true with actions=[]); return [] ONLY when feasible=false."
        ),
    )
    spoken_reply: str = Field(
        description=(
            "Short wrap-up reply for TTS: if feasible=true, write in past/completed tense "
            "as if the drop just finished (e.g. 'All done, dropped in your cup!'); "
            "if feasible=false, explain what is missing."
        )
    )
    obstacle_bowl_box: list[int] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description=(
            "Normalized [ymin, xmin, ymax, xmax] bounding box enclosing any supply bowl/container "
            "visible anywhere on the mat (even when picking loose mat items), or null if no bowl is visible."
        ),
    )
    obstacle_bowl_rim_height_mm: int | None = Field(
        default=None,
        ge=20,
        le=160,
        description=(
            "Approximate physical height of the visible supply bowl's open top rim above the mat in millimeters, "
            "or null if no bowl is visible."
        ),
    )

    @field_validator("obstacle_bowl_box")
    @classmethod
    def _validate_obstacle_bowl_box(cls, box: list[int] | None) -> list[int] | None:
        return PickDropAction._validate_normalized_box(box)


class VerificationResponse(BaseModel):
    """Post-drop visual check returned by Gemini 4 Hydrogen."""

    success: bool = Field(
        description="True if the item appears to have landed in the cup and is not lying on the mat."
    )
    reason: str = Field(description="Brief visual observation.")
    spoken_reply: str = Field(description="Short natural wrap-up message for TTS.")


class LocateItemResponse(BaseModel):
    """Single-item localization returned by Gemini 4 Hydrogen (no cup required)."""

    found: bool = Field(description="True if the requested target item is visible on the workspace mat.")
    pick_point: list[int] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Normalized [y, x] (0-1000) exact center of the target item on the mat.",
    )
    reason: str = Field(default="", description="Brief visual note if found or missing.")

    @field_validator("pick_point")
    @classmethod
    def _validate_locate_point(cls, pts: list[int] | None) -> list[int] | None:
        if pts is None:
            return None
        y, x = pts
        if not (0 <= y <= 1000 and 0 <= x <= 1000):
            raise ValueError(f"Point {pts} must be in normalized [0, 1000] range.")
        return pts


class CupMeasureResponse(BaseModel):
    """Two-view (overhead + angled wrist camera) physical measurement of a target cup."""

    cup_height_mm: int = Field(
        ge=30,
        le=160,
        description="Measured physical height of the target cup's open top rim above the tabletop mat in millimeters.",
    )
    cup_diameter_mm: int | None = Field(
        default=None,
        ge=50,
        le=180,
        description="Estimated outer diameter of the cup's top rim in millimeters (excluding any handle).",
    )
    reason: str = Field(default="", description="Brief visual summary of how cup dimensions were judged.")


class BowlMeasureResponse(BaseModel):
    """Two-view (overhead + angled wrist camera) physical measurement of a supply bowl."""

    bowl_rim_height_mm: int = Field(
        ge=20,
        le=160,
        description="Measured height of the supply bowl's open top rim above the tabletop mat in millimeters.",
    )
    bowl_diameter_mm: int | None = Field(
        default=None,
        ge=60,
        le=260,
        description="Estimated outer diameter of the bowl's top rim in millimeters.",
    )
    item_center_z_mm: int | None = Field(
        default=None,
        ge=5,
        le=150,
        description="Estimated physical height of the 3D CENTER of the top-layer treats/marshmallows inside the bowl above the mat in millimeters.",
    )
    fill_level: Literal["full", "half", "low", "empty"] = Field(
        default="half",
        description="Coarse fill level of treats inside the bowl.",
    )
    reason: str = Field(default="", description="Brief visual rationale for the height and fill estimate.")


_LOCATE_SYSTEM_PROMPT = """You are a precision overhead vision locator for a tabletop robot arm.
Given an overhead camera image of the workspace mat and a target item name:
1. Ignore any cup, the robot arm, and ArUco markers — locate ONLY the target item (e.g., a white mini marshmallow) on the mat.
2. If not visible, set found=false, pick_point=null, and explain briefly in reason.
3. If visible, set found=true and output pick_point=[y, x] in normalized 0..1000 coordinates at the exact center of the target item."""


_PLAN_SYSTEM_PROMPT = """You are the vision and spatial planner for a friendly, kid-safe SO-101 Marshmallow Butler & tabletop mini-manipulator arm (with compliant TPU jaws).
You can pick up small, lightweight, dry tabletop objects — both drink treats (marshmallows, sugar cubes, small candies) and small everyday objects (Lego bricks, wooden blocks, erasers, dice, coins, pens, bottle caps, small toys) — and place them in the cup.
Given an overhead camera image of the workspace and a user's request:
1. Check whether a target cup AND the requested item(s) are clearly visible.
2. SAFETY CHECK: Refuse (feasible=false, actions=[]) if the item is clearly too wide for the open gripper (>5 cm), heavy/dense metal, liquid-filled, sharp, or hazardous, or if the cup or requested item is missing.
3. Map each object to an item_type grip profile:
   - 'marshmallow' for marshmallows or soft, squishy, foam, plush, or delicate items
   - 'sugar_cube' for sugar cubes or small crisp cubes/candies
   - 'rigid_object' for solid/rigid items (Lego bricks, wooden blocks, erasers, dice, coins, pens, bottle caps, small toys)
4. Otherwise set feasible=true and output one action per requested item (or up to requested + 3 best-first distinct backup candidates if extra marshmallow backups are requested; max 5 delivered per run) using normalized [y, x] coordinates on a 0..1000 scale (top-left is [0, 0], bottom-right is [1000, 1000]). NEVER return feasible=true with an empty actions=[] list; if you cannot localize at least one valid pick_point and cup_point, set feasible=false:
   - pick_point: exact center of mass / grasp center of the item.
   - pick_box: tight [ymin, xmin, ymax, xmax] bounding box enclosing only the target item.
   - grasp_p1, grasp_p2: two opposite outer edges across the item's narrowest pinch axis (so the gripper rotates its wrist to pinch the narrow side of rectangular objects).
   - estimated_height_mm: approximate physical height in millimeters above the mat (e.g. 2 for coin, 10 for Lego brick, 15 for mini marshmallow, 25 for tall block).
   - cup_point: center of the open top rim of the target cup.
   - cup_box: tight [ymin, xmin, ymax, xmax] bounding box enclosing the cup rim, body, and any handle.
   - cup_height_mm: approximate physical height of the cup from the mat to its top rim in millimeters (e.g. 78 for short cup, 95 for mug, 120 for tall tumbler).
   - bowl_box, bowl_rim_height_mm, item_center_z_mm: ONLY if the chosen item sits inside a supply bowl/container, set bowl_box=[ymin, xmin, ymax, xmax] around the bowl, bowl_rim_height_mm to the bowl rim height above the mat, and item_center_z_mm to the height of the 3D center of that item above the mat (a typical bowl base is only ~3-5 mm thick, so a single bottom layer of ~15 mm mini marshmallows has center height ~11-14 mm, and 2 layers ~20-25 mm); leave all three null for loose items on the flat mat.
   - obstacle_bowl_box, obstacle_bowl_rim_height_mm (top-level on PlanResponse): ALWAYS set these whenever any supply bowl/container is visible anywhere on the workspace mat (even when all actions pick loose items on the flat mat), so the arm fences and detours around the bowl cleanly; leave them null ONLY if no bowl is visible.
5. When choosing among multiple identical visible items:
   - Always prefer loose items sitting directly on the flat mat first, using a bowl/container ONLY when no clear loose mat items are available or the user specifically asks for the bowl.
   - Always prefer closer items inside the inner top-down (-90 deg) reach zone (roughly within ~25 cm of the robot base) BEFORE farther items in the outer angled (-20 deg) reach zone, using outer far-reach items only when no clear closer items are available.
   - Prefer items clearly away from both the cup walls/handle and any bowl walls (at least ~10 cm from the cup rim and clear of the bowl rim) rather than one tucked beside the cup or bowl.
   - When picking from a bowl, pick a single treat near the middle of the inside of the bowl (targeting the center of one distinct item, not a gap between touching items), well clear of the bowl's inner walls. Never select any item crossed out with a red X.
If feasible=true, write spoken_reply in completed/past tense as a brief wrap-up without stating item quantities/counts (e.g. 'All done!' — never future tense like 'I'll pick it up' and never claim a count like 'I dropped five'). Keep spoken_reply concise and friendly (1 short sentence)."""

_VERIFY_SYSTEM_PROMPT = """You are verifying whether a tabletop robot arm successfully dropped the requested item into the cup.
Compare the current overhead workspace image with the requested task.
If the item is no longer sitting outside on the mat/tray (and did not spill beside the cup), set success=true.
If the item clearly missed and is visible next to the cup or still at the pickup spot, set success=false.
In spoken_reply, never claim a specific item count or quantity (the robot tracks actual completed drops)."""

_MEASURE_BOWL_SYSTEM_PROMPT = """You are a 3D metric vision estimator for a tabletop robot arm (SO-101).
You are given TWO images of the same workspace:
- Image 1: Overhead top-down view of the printed workspace mat (each ArUco black square is 45 mm wide; mini marshmallows are ~15 mm wide).
- Image 2: Angled side view from the robot's wrist camera looking across the supply bowl's rim and into the bowl.
Use both views together to estimate:
1. bowl_rim_height_mm: physical height of the supply bowl's open top rim above the tabletop mat in millimeters.
2. bowl_diameter_mm: outer diameter of the bowl's top rim in millimeters.
3. item_center_z_mm: physical height of the 3D CENTER of the top-layer treats/marshmallows inside the bowl above the tabletop mat in millimeters (typically <= bowl_rim_height_mm unless treats mound above the rim). Ground this carefully in layer count: a typical bowl base is only ~3-5 mm thick, so 1 sparse/single layer of ~15 mm mini marshmallows on the bottom has item_center_z_mm ~ 11-14 mm, and 2 stacked layers ~ 20-25 mm; only estimate 30+ mm if treats are piled 3+ layers high near/above the rim. Do not overestimate shallow 1-2 layer bowls when looking steeply down from the wrist camera.
4. fill_level: 'full' (near rim), 'half' (mid-bowl), 'low' (near bottom), or 'empty'."""

_MEASURE_CUP_SYSTEM_PROMPT = """You are a 3D metric vision estimator for a tabletop robot arm (SO-101).
You are given TWO images of the same workspace:
- Image 1: Overhead top-down view of the printed workspace mat (each ArUco black square is 45 mm wide; mini marshmallows are ~15 mm wide).
- Image 2: Angled side view from the robot's wrist camera looking across the target cup or mug from the side.
Use both views together to estimate:
1. cup_height_mm: physical height of the target cup's open top rim above the tabletop mat in millimeters (do not measure to a handle below the rim or to marshmallows inside).
2. cup_diameter_mm: outer diameter of the cup's top rim in millimeters (excluding any side handle)."""


def norm_yx_to_pixel(point_yx: list[int], width: int, height: int) -> tuple[float, float]:
    """Convert normalized Gemini [y, x] (0..1000) to image pixel (u, v)."""
    y_norm, x_norm = point_yx
    u = (x_norm / 1000.0) * width
    v = (y_norm / 1000.0) * height
    return u, v


def norm_box_to_pixels(box_yx: list[int], width: int, height: int) -> tuple[float, float, float, float]:
    """Convert normalized Gemini [ymin, xmin, ymax, xmax] (0..1000) to (u_min, v_min, u_max, v_max)."""
    ymin, xmin, ymax, xmax = box_yx
    return (
        (xmin / 1000.0) * width,
        (ymin / 1000.0) * height,
        (xmax / 1000.0) * width,
        (ymax / 1000.0) * height,
    )


class GeminiHydrogenBrain:
    """Discrete on-demand client for gemini-4-hydrogen."""

    def __init__(
        self,
        model: str = "gemini-4-hydrogen",
        thinking_level: str = "low",
        api_key: str | None = None,
        verify_thinking_level: str | None = "low",
        media_resolution: str | None = "medium",
        verify_media_resolution: str | None = "low",
    ) -> None:
        self.model = model
        self.thinking_level = self._resolve_thinking_level(thinking_level)
        self.verify_thinking_level = (
            self._resolve_thinking_level(verify_thinking_level)
            if verify_thinking_level is not None
            else self.thinking_level
        )
        self.media_resolution = self._resolve_media_resolution(media_resolution)
        self.verify_media_resolution = self._resolve_media_resolution(verify_media_resolution)
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    @staticmethod
    def _resolve_thinking_level(level: str) -> types.ThinkingLevel:
        mapping = {
            "low": types.ThinkingLevel.LOW,
            "medium": types.ThinkingLevel.MEDIUM,
            "high": types.ThinkingLevel.HIGH,
            "xhigh": types.ThinkingLevel.XHIGH,
        }
        key = level.strip().lower()
        if key not in mapping:
            raise ValueError(f"Unsupported thinking_level '{level}'. Expected one of {list(mapping)}.")
        return mapping[key]

    @staticmethod
    def _resolve_media_resolution(level: str | None) -> types.MediaResolution | None:
        if level is None:
            return None
        key = level.strip().lower()
        if key in ("", "default", "unspecified"):
            return None
        mapping = {
            "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
            "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
            "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported media_resolution '{level}'. Expected one of {list(mapping)}.")
        return mapping[key]

    def _generate_structured(
        self,
        overhead_jpeg: bytes,
        user_prompt: str,
        system_prompt: str,
        response_schema: (
            type[PlanResponse]
            | type[VerificationResponse]
            | type[LocateItemResponse]
            | type[BowlMeasureResponse]
            | type[CupMeasureResponse]
        ),
        thinking_level: types.ThinkingLevel,
        media_resolution: types.MediaResolution | None,
        extra_jpegs: list[bytes] | None = None,
    ):
        cfg_kwargs: dict[str, object] = {
            "system_instruction": system_prompt,
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        }
        if media_resolution is not None:
            cfg_kwargs["media_resolution"] = media_resolution

        parts: list[object] = [types.Part.from_bytes(data=overhead_jpeg, mime_type="image/jpeg")]
        for img_bytes in extra_jpegs or ():
            parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
        parts.append(user_prompt)

        response = self.client.models.generate_content(
            model=self.model,
            contents=parts,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        if response.parsed is None:
            raise RuntimeError(f"Gemini returned unparsed response: {response.text}")
        return response.parsed

    def plan_task(
        self,
        overhead_jpeg: bytes,
        request_text: str,
        mode: str = "toy",
        bowl_context: str = "",
        cup_context: str = "",
    ) -> PlanResponse:
        """Analyze one stationary overhead frame + text request and return a structured plan."""
        del mode
        prompt = f"User request: {request_text}"
        if bowl_context.strip():
            prompt = f"{prompt}\n{bowl_context.strip()}"
        if cup_context.strip():
            prompt = f"{prompt}\n{cup_context.strip()}"
        return self._generate_structured(
            overhead_jpeg=overhead_jpeg,
            user_prompt=prompt,
            system_prompt=_PLAN_SYSTEM_PROMPT,
            response_schema=PlanResponse,
            thinking_level=self.thinking_level,
            media_resolution=self.media_resolution,
        )

    def measure_cup(
        self,
        overhead_jpeg: bytes,
        wrist_side_jpeg: bytes,
        *,
        camera_z_mm: int | None = None,
    ) -> CupMeasureResponse:
        """Estimate cup rim height and outer rim diameter from overhead + angled wrist views."""
        cam_note = (
            f" The angled wrist camera was positioned approximately {camera_z_mm} mm above the mat."
            if camera_z_mm is not None
            else ""
        )
        prompt = (
            f"Measure the target cup/mug using Image 1 (overhead) and Image 2 (angled wrist view).{cam_note}"
        )
        return self._generate_structured(
            overhead_jpeg=overhead_jpeg,
            user_prompt=prompt,
            system_prompt=_MEASURE_CUP_SYSTEM_PROMPT,
            response_schema=CupMeasureResponse,
            thinking_level=self.thinking_level,
            media_resolution=self.media_resolution,
            extra_jpegs=[wrist_side_jpeg],
        )

    def measure_bowl(
        self,
        overhead_jpeg: bytes,
        wrist_side_jpeg: bytes,
        *,
        camera_z_mm: int | None = None,
        item_type: str = "marshmallow",
    ) -> BowlMeasureResponse:
        """Estimate bowl rim height, diameter, and treat surface height from overhead + angled wrist views."""
        cam_note = (
            f" The angled wrist camera was positioned approximately {camera_z_mm} mm above the mat."
            if camera_z_mm is not None
            else ""
        )
        prompt = (
            f"Measure the supply bowl holding the {item_type}(s) using Image 1 (overhead) and Image 2 (angled wrist view).{cam_note}"
        )
        return self._generate_structured(
            overhead_jpeg=overhead_jpeg,
            user_prompt=prompt,
            system_prompt=_MEASURE_BOWL_SYSTEM_PROMPT,
            response_schema=BowlMeasureResponse,
            thinking_level=self.thinking_level,
            media_resolution=self.media_resolution,
            extra_jpegs=[wrist_side_jpeg],
        )

    def verify_drop(self, overhead_jpeg: bytes, request_text: str) -> VerificationResponse:
        """Verify post-drop workspace state from a fresh stationary overhead frame."""
        return self._generate_structured(
            overhead_jpeg=overhead_jpeg,
            user_prompt=f"Verify completion of request: {request_text}",
            system_prompt=_VERIFY_SYSTEM_PROMPT,
            response_schema=VerificationResponse,
            thinking_level=self.verify_thinking_level,
            media_resolution=self.verify_media_resolution,
        )

    def locate_item(self, overhead_jpeg: bytes, target_name: str = "marshmallow") -> LocateItemResponse:
        """Locate one target item on the overhead frame and return normalized [y, x] center."""
        return self._generate_structured(
            overhead_jpeg=overhead_jpeg,
            user_prompt=f"Locate the {target_name} on the workspace mat.",
            system_prompt=_LOCATE_SYSTEM_PROMPT,
            response_schema=LocateItemResponse,
            thinking_level=self.thinking_level,
            media_resolution=self.media_resolution,
        )
