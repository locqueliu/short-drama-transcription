from __future__ import annotations
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# ============================================================
# Pass 1: Scout & Global Series Bible Schemas
# ============================================================

class OnscreenTitleCard(BaseModel):
    t_sec: float = Field(description="画面出现该名牌/花字的时间戳（秒，直接读取左上角黄字时间码）")
    name: str = Field(description="花字显示的人物标准姓名，严格按画面文字抄录")
    title_or_role: str = Field(description="花字附带的头衔/身份描述，无则填''")


class ScoutCharacterSighting(BaseModel):
    temp_label: str = Field(description="本集内临时标签，如 '黑西装青年' 或已知姓名")
    observed_names: List[str] = Field(default_factory=list, description="本集硬字幕、花字或语音中别人对该角色的称呼或真名")
    gender_age: str = Field(description="性别与大致年龄层，如 '男/25岁左右'")
    voice_timbre: str = Field(description="角色嗓音音色特征，如 '低沉慵懒男声'、'清冷克制女声'")
    outfit_and_features: str = Field(description="本集发型、服装、显著外貌锚点")
    best_face_sec: Optional[float] = Field(default=None, description="本集该角色正脸最清晰、无遮挡的一秒左上角时间码；若全程未露正脸填 null")
    role_summary: str = Field(description="本集此人做了什么（一句话）")


class EpisodeScoutReport(BaseModel):
    episode_num: int
    title_cards: List[OnscreenTitleCard] = Field(default_factory=list, description="本集所有人物出场名牌花字或重要屏幕艺术字")
    proper_nouns_from_subtitles: List[str] = Field(
        default_factory=list,
        description="从画面硬字幕与花字中直接确认的所有人名、姓氏、家族名、城市/地名、组织头衔（如暗脉文将、香江、鹿家等）"
    )
    characters: List[ScoutCharacterSighting] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list, description="本集出现的具体场景地点列表")
    opening_shot: str = Field(description="本集开场前5秒画面与声音描述")
    core_plot: str = Field(description="本集核心剧情3句话梗概")
    cliffhanger_shot: str = Field(description="本集最后一幕卡点画面与悬念")


class ReferenceFrame(BaseModel):
    episode_num: int = Field(description="集数编号")
    t_sec: float = Field(description="该集内正脸清晰的时间码（秒）")
    note: str = Field(description="帧说明，如 '正脸带名牌花字'")


class CanonicalCharacter(BaseModel):
    id: str = Field(description="全局唯一角色ID，如 C01, C02 ...")
    canonical_name: str = Field(description="角色标准真名（若前几集尚未揭晓全名，用最准确身份或姓氏称呼）")
    aliases_and_titles: List[str] = Field(default_factory=list, description="剧中出现的别称、称呼、头衔，如 ['哥', '冥哥', '段氏暗脉少主']")
    gender: Literal["male", "female", "unknown"]
    voice_signature: str = Field(description="跨集辨识该角色画外音的嗓音与说话习惯锚点")
    visual_anchor: str = Field(description="跨集稳定的面部特征、发型与常见穿搭锚点")
    persona_brief: str = Field(description="表面身份与核心人设/动机简述")
    reference_frames: List[ReferenceFrame] = Field(
        default_factory=list,
        description="用于自动截取定妆照的清晰正脸帧（严禁选未露正脸的帧）"
    )


class CanonicalLocation(BaseModel):
    id: str = Field(description="全局唯一场景ID，如 LOC_01, LOC_02 ...")
    name: str = Field(description="标准场景名称，如 '婚礼酒店·二楼回廊'")
    visual_desc: str = Field(description="场景装修特征与空间层级关系（如二楼俯瞰一楼宴会厅）")


class KeyProp(BaseModel):
    id: str = Field(description="全局道具ID，如 P01 ...")
    name: str = Field(description="关键道具名")
    owner_or_rel: str = Field(description="归属或关联角色ID")
    symbolic_func: str = Field(description="剧情作用或隐喻功能")


class EpisodeContinuityEntry(BaseModel):
    episode_num: int
    working_title: str = Field(description="为本集拟定的简短精准标题（4-8字）")
    summary: str = Field(description="经全局人物对齐后的本集剧情摘要")
    ending_hook: str = Field(description="本集结尾卡点状态，供下一集衔接")


class SeriesBible(BaseModel):
    drama_title: str
    genre_tags: List[str]
    proper_noun_glossary: List[str] = Field(description="全剧标准专有名词词表（人名、地名、家族、势力术语）")
    characters: List[CanonicalCharacter]
    locations: List[CanonicalLocation]
    key_props: List[KeyProp] = Field(default_factory=list)
    episode_map: List[EpisodeContinuityEntry]


# ============================================================
# Pass 2 & Pass 3: Deep Breakdown IR Schemas (short_drama_ir_v2)
# ============================================================

class ScriptEvent(BaseModel):
    t: str = Field(description="事件发生起止或瞬时时间码，格式 MM:SS.d 或 MM:SS.d-MM:SS.d，直接抄录画面左上角黄字时间码水印")
    event_type: Literal["spoken", "offscreen_speech", "inner_os", "pa_or_phone", "action", "onscreen_text", "sfx_or_bgm"] = Field(
        description=(
            "spoken=画面内角色张嘴说话(口型同步); "
            "offscreen_speech=画外音/反应镜头(画面拍听者或远景，声音来自不在画面或未张嘴的另一角色); "
            "inner_os=内心独白(角色在画面但闭嘴，带混响心声); "
            "pa_or_phone=司仪广播/电话另一端; "
            "action=关键肢体动作/眼神/微表情/镜头调度; "
            "onscreen_text=人物名牌花字/手机屏幕/画作文字特写; "
            "sfx_or_bgm=关键环境音效(耳光/关门/碎裂)或BGM情绪骤变/歌词"
        )
    )
    actor_or_speaker_id: str = Field(
        description="执行动作或说话的角色ID（必须优先使用 SeriesBible 中的 C01/C02...；一次性路人用 LOCAL_司仪 / LOCAL_宾客 等；纯环境音效/BGM填 ENV）"
    )
    target_id: Optional[str] = Field(default=None, description="对话听众或动作承受方的角色ID，无明确对象填 null")
    tone_or_expression: Optional[str] = Field(default=None, description="亲耳听到的语气情绪 + 画面微表情/运镜景别简注，如 '低沉慵懒带调侃 / 二楼俯拍视线'")
    content: str = Field(
        description="完整逐字台词（融合画面硬字幕标准字形 + 原生音轨听到的无字幕前缀语气词如'怎么，...'）或高信息密度动作/画面描述"
    )
    is_recap_overlap: bool = Field(default=False, description="若属于片头重播上一集结尾的回叠内容则标为 true")


class RelationDelta(BaseModel):
    source_id: str = Field(description="关系发起方角色ID")
    target_id: str = Field(description="关系对象角色ID")
    change: str = Field(description="本节拍造成的关系/认知/筹码变化")


class NarrativeBeat(BaseModel):
    beat_id: str = Field(description="节拍编号，如 B01, B02 ...")
    time_range: str = Field(description="节拍时间范围，格式 MM:SS.d-MM:SS.d")
    location_id: str = Field(description="场景ID（LOC_xx 或新场景名）")
    time_of_day: Literal["day", "night", "indoor_lit", "unknown"] = "indoor_lit"
    narrative_func: str = Field(description="叙事功能标签，如 hook_setup / persona_contrast / silent_sabotage / cliffhanger_reversal")
    camera_and_visual_style: str = Field(description="本段核心景别、机位调度（如二楼俯拍与一楼交叉剪辑）、光影氛围")
    audio_atmosphere: str = Field(description="亲耳听到的BGM曲风/歌词、节奏卡点与环境音特征")
    events: List[ScriptEvent]
    plot_state_delta: str = Field(description="本节拍推动的实质剧情状态变化")
    relation_deltas: List[RelationDelta] = Field(default_factory=list)


class UncertainSpan(BaseModel):
    start_time: str = Field(description="存疑片段起始时间码，直接抄左上角黄字 MM:SS.d")
    end_time: str = Field(description="存疑片段结束时间码，直接抄左上角黄字 MM:SS.d（跨度建议 3~10 秒）")
    reason: str = Field(description="存疑原因，如 '快切不足0.5秒细节看不清'、'多人同时抢话需5FPS核对口型'")


class WindowBreakdownResult(BaseModel):
    window_index: int
    start_sec: float
    end_sec: float
    beats: List[NarrativeBeat]
    uncertain_spans: List[UncertainSpan] = Field(
        default_factory=list,
        description="仅当存在2FPS无法100%看清的关键快切、小字特写或复杂多人抢话时填写，将触发5FPS超清显微镜视频复核"
    )


class EpisodeMetadata(BaseModel):
    episode_id: str = Field(description="如 EP01")
    episode_num: int
    title: str
    duration_sec: float
    recap_overlap_sec: float = Field(description="片头与上一集结尾物理音画回叠的秒数，无则 0.0")
    pacing_pattern: str = Field(description="本集节奏模型概述")
    core_arc: str = Field(description="本集核心戏剧弧光（一句话）")
    primary_twist_time: Optional[str] = Field(default=None, description="本集核心反转发生时间码 MM:SS.d")
    cliffhanger_time: str = Field(description="本集结尾钩子时间码 MM:SS.d")


class EpisodeIR(BaseModel):
    schema_version: str = "short_drama_ir_v2"
    episode_meta: EpisodeMetadata
    appearing_character_ids: List[str]
    appearing_location_ids: List[str]
    beats: List[NarrativeBeat]
    continuity_hooks: List[str] = Field(description="本集留给后续集数的未解悬念或行动钩子")
