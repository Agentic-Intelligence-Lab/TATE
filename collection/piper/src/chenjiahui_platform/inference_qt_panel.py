from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .checkpoint_assets import CheckpointAsset
from .inference_session import (
    InferenceCapabilities,
    InferenceRuntimeAdapter,
    InferenceSelection,
    InferenceSession,
    InferenceStateError,
    ServerState,
)


INFERENCE_PANEL_STYLE = """
QFrame#inferencePanel {
    background: #FFFFFF;
    border: 1px solid #DDE4EE;
    border-radius: 18px;
}
QScrollArea#inferencePageScroll,
QScrollArea#inferencePageScroll QWidget#qt_scrollarea_viewport,
QWidget#inferencePageContent {
    background: transparent;
    border: none;
}
QFrame#inferenceStatus {
    background: #F5F7FA;
    border: 1px solid #DDE4EE;
    border-radius: 12px;
}
QFrame#inferenceStatus[severity="ready"] {
    background: #F0F9F7;
    border: 1px solid #CDEBE4;
}
QFrame#inferenceStatus[severity="blocked"] {
    background: #FFF8EC;
    border: 1px solid #F0D9B2;
}
QFrame#inferenceStatus[severity="error"] {
    background: #FFF0F0;
    border: 1px solid #EDC5C5;
}
QFrame#inferenceModelCard, QFrame#inferenceControlCard {
    background: #F8FAFC;
    border: 1px solid #E1E7F0;
    border-radius: 14px;
}
QFrame#inferenceBlockerCard {
    background: #FFFBF3;
    border: 1px solid #F0DFC0;
    border-radius: 14px;
}
QFrame#inferenceLogCard {
    background: #111C2E;
    border: 1px solid #1E2A3D;
    border-radius: 14px;
}
QScrollArea#inferenceBlockerScroll {
    background: transparent;
    border: none;
}
QScrollArea#inferenceBlockerScroll QWidget#qt_scrollarea_viewport {
    background: transparent;
}
QLabel#inferenceEyebrow {
    color: #0E8A73;
    font-size: 10px;
    font-weight: 700;
}
QLabel#inferenceTitle {
    color: #17233C;
    font-size: 24px;
    font-weight: 700;
}
QLabel#inferenceSubtitle, QLabel#inferenceMuted {
    color: #5F6F78;
    font-size: 11px;
}
QLabel#inferenceCardTitle {
    color: #17233C;
    font-size: 13px;
    font-weight: 700;
}
QFrame#inferenceLogCard QLabel#inferenceCardTitle {
    color: #F8FAFC;
}
QFrame#inferenceBlockerCard QLabel#inferenceMuted {
    color: #745A2C;
}
QLabel#inferenceStatusText {
    color: #526174;
    font-size: 12px;
    font-weight: 700;
}
QFrame#inferenceStatus[severity="ready"] QLabel#inferenceStatusText {
    color: #075E4F;
}
QFrame#inferenceStatus[severity="blocked"] QLabel#inferenceStatusText {
    color: #895411;
}
QFrame#inferenceStatus[severity="error"] QLabel#inferenceStatusText {
    color: #9A3838;
}
QLabel#inferenceLoadedBadge {
    background: #EEF2F7;
    color: #66758A;
    border: 1px solid #DCE3EC;
    border-radius: 13px;
    padding: 6px 12px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#inferenceLoadedBadge[loaded="true"] {
    background: #E7F6F2;
    color: #08715E;
    border: 1px solid #C7E8E0;
}
QLabel#inferenceLoadedBadge[loaded="unknown"] {
    background: #FFF0F0;
    color: #9A3838;
    border: 1px solid #EDC5C5;
}
QLabel#inferenceSafetyBadge {
    background: #FFF4E5;
    color: #9A5A14;
    border: 1px solid #F0D6AC;
    border-radius: 13px;
    padding: 6px 12px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#inferenceValue {
    color: #17233C;
    font-size: 12px;
    font-weight: 700;
}
QLabel#inferencePath {
    background: #ECF1F7;
    color: #334E68;
    border: 1px solid #E0E7EF;
    border-radius: 8px;
    padding: 8px 11px;
    font-family: "Noto Sans Mono CJK SC";
    font-size: 10px;
}
QLabel#inferencePrompt {
    background: #FFFFFF;
    color: #17233C;
    border: 1px solid #D8E2EC;
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#inferenceAssetBadge {
    background: #FFF4E5;
    color: #9A5A14;
    border: 1px solid #F0D6AC;
    border-radius: 11px;
    padding: 4px 9px;
    font-size: 9px;
    font-weight: 700;
}
QLabel#inferenceFlowStep {
    background: #EAF1F8;
    color: #334E68;
    border: 1px solid #D8E2EC;
    border-radius: 10px;
    padding: 7px 8px;
    font-size: 9px;
    font-weight: 700;
}
QLabel#inferenceFlowArrow {
    color: #8A98AA;
    font-size: 12px;
    font-weight: 700;
}
QLabel#inferenceCountBadge {
    background: #F8E8C9;
    color: #8A5514;
    border-radius: 10px;
    padding: 3px 8px;
    font-size: 9px;
    font-weight: 700;
}
QFrame#inferencePanel QComboBox {
    min-height: 38px;
    background: #FFFFFF;
    border: 1px solid #D8E0EB;
    border-radius: 9px;
    padding: 0 11px;
    color: #17233C;
    font-size: 11px;
    font-weight: 600;
}
QFrame#inferencePanel QComboBox:hover,
QFrame#inferencePanel QComboBox:focus {
    border: 1px solid #0E8A73;
}
QPushButton#inferencePrimary, QPushButton#inferenceSuccess,
QPushButton#inferenceDanger, QPushButton#inferenceWarning,
QPushButton#inferenceSecondary {
    min-height: 39px;
    border-radius: 9px;
    padding: 0 12px;
    font-size: 11px;
    font-weight: 700;
}
QPushButton#inferencePrimary {
    background: #315E81;
    color: white;
    border: 1px solid #315D7A;
}
QPushButton#inferenceSuccess {
    background: #0E8A73;
    color: white;
    border: 1px solid #0E8A73;
}
QPushButton#inferenceDanger {
    background: #A94A4A;
    color: white;
    border: 1px solid #A94A4A;
}
QPushButton#inferenceWarning {
    background: #FFF4E5;
    color: #9A5A14;
    border: 1px solid #E7C794;
}
QPushButton#inferenceSecondary {
    background: #FFFFFF;
    color: #334E68;
    border: 1px solid #CDD7E4;
}
QPushButton#inferencePrimary:hover {
    background: #264E6D;
}
QPushButton#inferenceSuccess:hover {
    background: #08715E;
}
QPushButton#inferenceDanger:hover {
    background: #923D3D;
}
QPushButton#inferenceWarning:hover {
    background: #FCE7C7;
    border: 1px solid #D8A65E;
}
QPushButton#inferenceSecondary:hover {
    background: #F0F9F7;
    border: 1px solid #0E8A73;
}
QPushButton#inferencePrimary:disabled, QPushButton#inferenceSuccess:disabled,
QPushButton#inferenceDanger:disabled, QPushButton#inferenceWarning:disabled,
QPushButton#inferenceSecondary:disabled {
    background: #E8EDF3;
    color: #6F7D91;
    border: 1px solid #DDE4EC;
}
QTextEdit#inferenceLog {
    background: #0D1727;
    color: #C8D4E3;
    border: none;
    border-radius: 9px;
    padding: 9px;
    font-family: "Noto Sans Mono CJK SC";
    font-size: 10px;
}
"""


BLOCKER_TRANSLATIONS = {
    "project is disabled or its task prompt is unreviewed": "项目已禁用，或项目任务 prompt 尚未审核",
    "runtime adapter has no full checkpoint SHA-256 load gate": (
        "真实适配器尚未声明加载前全量 SHA-256 校验"
    ),
    "project has not enabled the inference mode": "项目尚未启用 inference 模式",
    "project start_pose is still the all-zero placeholder": "起始位仍是 14 维全零占位值",
    "real inference adapter is not implemented": "Logistics 真实推理适配器尚未实现",
    "robot profile is not active-control ready": "机器人配置尚未通过主动控制审核",
    "checkpoint contract does not match robot/policy profiles": (
        "checkpoint 的维度、动作、频率或相机合同与项目不一致"
    ),
    "policy profile is not execution-ready for this model contract": (
        "策略配置尚未对该模型合同开放执行"
    ),
    "cross-project active-control lock is not ready": "跨项目主动控制锁尚未就绪",
    "rollout capture/review adapter is not implemented": "Rollout 采集、评分与提交适配器尚未实现",
    "checkpoint task prompt has not been reconciled with the project": (
        "checkpoint 任务 prompt 尚未与当前项目对齐"
    ),
    "checkpoint runtime binding is not execution-reviewed": "checkpoint runtime binding 尚未通过执行审核",
    "RTC model-side guidance adapter is not implemented": "RTC model-side guidance 尚未接入真实 solver",
    "checkpoint has no project execution binding": "当前项目没有为该 checkpoint 建立执行绑定",
    "checkpoint execution binding identity or digest is stale": (
        "checkpoint 身份或摘要与项目执行绑定不一致"
    ),
    "checkpoint immutable lifecycle status is not explicitly approved": (
        "checkpoint 当前不可变生命周期状态尚未在项目 binding 中明确批准"
    ),
    "checkpoint execution binding project or profile digest is stale": (
        "项目任务、机器人、策略或推理 profile 已变化，checkpoint 绑定需要重新审核"
    ),
    "checkpoint runtime adapter binding is missing or incompatible": (
        "checkpoint 尚未绑定兼容且有实现指纹的 runtime adapter"
    ),
    "checkpoint binding does not require full SHA-256 before load": (
        "checkpoint 绑定尚未强制加载前完整 SHA-256 校验"
    ),
    "checkpoint execution contract attestation is unreviewed or dimensionally invalid": (
        "checkpoint 执行合同尚未审核，或 order/units 与 state/action 维度不一致"
    ),
    "LEGACY execution adapter is not reviewed": "Legacy 执行适配器尚未审核",
    "RTC execution adapter is not reviewed": "RTC inference-guidance 适配器尚未审核",
    "checkpoint metadata identity is not declared": (
        "checkpoint 尚未声明 metadata.pt 的不可变身份"
    ),
    "Logistics PI0.5 model-server adapter is not implemented": (
        "Logistics PI0.5 模型服务适配器尚未实现"
    ),
    "model server does not require full SHA-256 before load": (
        "模型服务尚未强制加载前的完整 SHA-256 校验"
    ),
    "checkpoint model-server binding identity is missing or incompatible": (
        "checkpoint 的模型服务 binding 缺失或实现指纹不匹配"
    ),
}

ASSET_STATUS_LABELS = {
    "import_verified": "仅导入验证",
    "offline_validated": "离线验证通过",
    "evaluated": "评测完成",
    "promoted": "已批准部署",
}


def _translate_blocker(value: str) -> str:
    if value.startswith("checkpoint asset status is not execution-ready:"):
        status = value.rsplit(":", 1)[-1].strip()
        return f"checkpoint 状态 {status!r} 尚未通过执行审核"
    if value.startswith("checkpoint execution binding is not reviewed:"):
        status = value.rsplit(":", 1)[-1].strip()
        return f"checkpoint 项目绑定仍处于 {status!r}，尚未通过执行审核"
    return BLOCKER_TRANSLATIONS.get(value, value)


def _label(text: str, object_name: str, *, word_wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(object_name)
    widget.setWordWrap(word_wrap)
    return widget


def _set_dynamic_property(widget: Any, name: str, value: str) -> None:
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


class InferencePanel(QFrame):
    """Qt presentation of the RISE orchestration flow, with no hardware calls."""

    offline_check_requested = pyqtSignal()
    action_requested = pyqtSignal(str)
    strategy_changed = pyqtSignal()
    interlock_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("inferencePanel")
        self.setStyleSheet(INFERENCE_PANEL_STYLE)
        self.session = InferenceSession()
        self.runtime_adapter: InferenceRuntimeAdapter | None = None
        self.current_asset: CheckpointAsset | None = None
        self.current_preview: dict[str, Any] | None = None
        self._selection_log_key: tuple[str, str, str] | None = None
        self._build()
        self.append_log("推理控制台已就绪；模型服务与真机控制独立门控。")
        self.append_log("加载模型只启动 loopback server，不会访问相机、CAN 或机器人。")

    def _build(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        self.page_scroll = QScrollArea()
        self.page_scroll.setObjectName("inferencePageScroll")
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.page_content = QWidget()
        self.page_content.setObjectName("inferencePageContent")
        self.page_content.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Ignored
        )
        layout = QVBoxLayout(self.page_content)
        layout.setSizeConstraint(QLayout.SetMinimumSize)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(11)

        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title_stack.setSpacing(2)
        title_stack.addWidget(_label("POLICY INFERENCE", "inferenceEyebrow"))
        title_stack.addWidget(_label("策略推理控制台", "inferenceTitle"))
        title_stack.addWidget(
            _label(
                "为当前项目安全编排 checkpoint、RTC、Rollout 与人工接管。",
                "inferenceSubtitle",
                word_wrap=True,
            )
        )
        header.addLayout(title_stack, 1)
        badge_stack = QHBoxLayout()
        badge_stack.setSpacing(7)
        badge_stack.setAlignment(Qt.AlignTop)
        self.safety_badge = _label("真实推理安全锁定", "inferenceSafetyBadge")
        self.safety_badge.setAlignment(Qt.AlignCenter)
        badge_stack.addWidget(self.safety_badge)
        self.loaded_badge = _label("已加载：无", "inferenceLoadedBadge")
        self.loaded_badge.setProperty("loaded", "false")
        self.loaded_badge.setAlignment(Qt.AlignCenter)
        badge_stack.addWidget(self.loaded_badge)
        header.addLayout(badge_stack)
        layout.addLayout(header)

        self.status_frame = QFrame()
        self.status_frame.setObjectName("inferenceStatus")
        self.status_frame.setProperty("severity", "neutral")
        status_layout = QHBoxLayout(self.status_frame)
        status_layout.setContentsMargins(13, 10, 13, 10)
        status_layout.addWidget(_label("●", "inferenceEyebrow"))
        self.status_text = _label(
            "请在左侧选择 checkpoint。",
            "inferenceStatusText",
            word_wrap=True,
        )
        status_layout.addWidget(self.status_text, 1)
        layout.addWidget(self.status_frame)

        cards = QGridLayout()
        cards.setHorizontalSpacing(10)
        cards.setVerticalSpacing(10)
        cards.addWidget(self._build_model_card(), 0, 0)
        cards.addWidget(self._build_control_card(), 0, 1)
        cards.setColumnStretch(0, 1)
        cards.setColumnStretch(1, 1)
        layout.addLayout(cards)

        bottom = QGridLayout()
        bottom.setHorizontalSpacing(10)
        bottom.addWidget(self._build_blocker_card(), 0, 0)
        bottom.addWidget(self._build_log_card(), 0, 1)
        bottom.setColumnStretch(0, 6)
        bottom.setColumnStretch(1, 5)
        layout.addLayout(bottom, 1)
        self.page_scroll.setWidget(self.page_content)
        outer_layout.addWidget(self.page_scroll)
        self._refresh_controls()

    def _build_model_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("inferenceModelCard")
        card.setMinimumHeight(238)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(_label("01  /  模型与策略", "inferenceCardTitle"))

        self.selection_value = _label(
            "未选择 checkpoint", "inferenceValue", word_wrap=True
        )
        self.selection_value.setMinimumWidth(0)
        self.selection_value.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        layout.addWidget(self.selection_value)
        asset_meta = QHBoxLayout()
        asset_meta.setSpacing(6)
        self.asset_status_badge = _label("等待选择", "inferenceAssetBadge")
        self.asset_status_badge.setAlignment(Qt.AlignCenter)
        asset_meta.addWidget(self.asset_status_badge)
        asset_meta.addStretch(1)
        layout.addLayout(asset_meta)
        self.asset_path_value = _label(
            "选择后显示唯一资产目录", "inferencePath"
        )
        self.asset_path_value.setFixedHeight(32)
        self.asset_path_value.setMinimumWidth(0)
        self.asset_path_value.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        self.asset_path_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.asset_path_value)

        mode_row = QHBoxLayout()
        mode_row.addWidget(_label("推理策略", "inferenceMuted"))
        self.strategy_box = QComboBox()
        self.strategy_box.addItem("异步推理＋平滑衔接（Legacy）", "legacy")
        self.strategy_box.addItem("RTC inference-time", "rtc")
        self.strategy_box.currentIndexChanged.connect(
            lambda _index: self.strategy_changed.emit()
        )
        mode_row.addWidget(self.strategy_box, 1)
        layout.addLayout(mode_row)

        self.contract_value = _label(
            "H=50 · control 30 Hz · infer 3 Hz",
            "inferenceMuted",
            word_wrap=True,
        )
        layout.addWidget(self.contract_value)

        buttons = QHBoxLayout()
        self.offline_check_button = QPushButton("生成离线检查")
        self.offline_check_button.setObjectName("inferenceSecondary")
        self.offline_check_button.setToolTip("生成不访问硬件的离线检查清单")
        self.offline_check_button.clicked.connect(self.offline_check_requested.emit)
        buttons.addWidget(self.offline_check_button, 1)
        self.load_button = QPushButton("加载模型服务")
        self.load_button.setObjectName("inferencePrimary")
        self.load_button.setToolTip(
            "完整校验当前 checkpoint，启动 loopback 模型服务并执行合成输入预检"
        )
        self.load_button.clicked.connect(
            lambda: self.action_requested.emit("load")
        )
        buttons.addWidget(self.load_button, 1)
        layout.addLayout(buttons)

        self.unload_button = QPushButton("卸载模型服务")
        self.unload_button.setObjectName("inferenceSecondary")
        self.unload_button.setToolTip("关闭当前模型服务后，才能加载其他 checkpoint")
        self.unload_button.clicked.connect(
            lambda: self.action_requested.emit("unload")
        )
        layout.addWidget(self.unload_button)
        return card

    def _build_control_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("inferenceControlCard")
        card.setMinimumHeight(238)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(_label("02  /  Rollout 与接管", "inferenceCardTitle"))
        flow = QHBoxLayout()
        flow.setSpacing(4)
        for index, title in enumerate(("1  加载权重", "2  恢复起始位", "3  开始 Rollout")):
            step = _label(title, "inferenceFlowStep")
            step.setAlignment(Qt.AlignCenter)
            flow.addWidget(step, 1)
            if index < 2:
                arrow = _label("›", "inferenceFlowArrow")
                arrow.setAlignment(Qt.AlignCenter)
                flow.addWidget(arrow)
        layout.addLayout(flow)

        layout.addWidget(_label("PROMPT / 实际模型指令", "inferenceMuted"))
        self.prompt_value = _label(
            "选择 checkpoint 后显示密封 Prompt。",
            "inferencePrompt",
            word_wrap=True,
        )
        self.prompt_value.setMinimumWidth(0)
        self.prompt_value.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.prompt_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.prompt_value.setToolTip(
            "这是当前 checkpoint 实际送入模型的 canonical prompt"
        )
        layout.addWidget(self.prompt_value)
        self.start_notice = _label("点击开始即运动；请清空区域并备好急停。", "inferenceMuted")
        self.start_notice.setWordWrap(True)
        layout.addWidget(self.start_notice)
        layout.addStretch(1)
        first_row = QGridLayout()
        self.restore_button = QPushButton("恢复起始位")
        self.restore_button.setObjectName("inferenceSecondary")
        self.restore_button.clicked.connect(
            lambda: self.action_requested.emit("restore")
        )
        first_row.addWidget(self.restore_button, 0, 0)
        self.start_button = QPushButton("开始 Rollout")
        self.start_button.setObjectName("inferenceSuccess")
        self.start_button.clicked.connect(
            lambda: self.action_requested.emit("start")
        )
        first_row.addWidget(self.start_button, 0, 1)
        self.stop_button = QPushButton("停止评分")
        self.stop_button.setObjectName("inferenceWarning")
        self.stop_button.setToolTip("停止本轮 Rollout，完成评分并保留已加载权重")
        self.stop_button.clicked.connect(
            lambda: self.action_requested.emit("stop")
        )
        first_row.addWidget(self.stop_button, 0, 2)
        first_row.setColumnStretch(0, 1)
        first_row.setColumnStretch(1, 1)
        first_row.setColumnStretch(2, 1)
        layout.addLayout(first_row)

        second_row = QHBoxLayout()
        self.takeover_button = QPushButton("停止并接管")
        self.takeover_button.setObjectName("inferenceDanger")
        self.takeover_button.clicked.connect(
            lambda: self.action_requested.emit("takeover")
        )
        second_row.addWidget(self.takeover_button, 2)
        self.finish_takeover_button = QPushButton("结束接管")
        self.finish_takeover_button.setObjectName("inferenceSecondary")
        self.finish_takeover_button.setToolTip("结束人工接管并进入本轮复核流程")
        self.finish_takeover_button.clicked.connect(
            lambda: self.action_requested.emit("finish_takeover")
        )
        second_row.addWidget(self.finish_takeover_button, 1)
        layout.addLayout(second_row)
        return card

    def _build_blocker_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("inferenceBlockerCard")
        card.setMinimumHeight(166)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(7)
        heading = QHBoxLayout()
        heading.addWidget(_label("真实运行门控", "inferenceCardTitle"))
        heading.addStretch(1)
        self.blocker_count_badge = _label("等待检查", "inferenceCountBadge")
        self.blocker_count_badge.setAlignment(Qt.AlignCenter)
        heading.addWidget(self.blocker_count_badge)
        layout.addLayout(heading)
        self.blocker_text = _label(
            "选择 checkpoint 后显示。", "inferenceMuted", word_wrap=True
        )
        self.blocker_text.setMinimumWidth(0)
        self.blocker_text.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.blocker_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        blocker_scroll = QScrollArea()
        blocker_scroll.setObjectName("inferenceBlockerScroll")
        blocker_scroll.setWidgetResizable(True)
        blocker_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        blocker_scroll.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Ignored
        )
        blocker_scroll.setWidget(self.blocker_text)
        layout.addWidget(blocker_scroll, 1)
        return card

    def _build_log_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("inferenceLogCard")
        card.setMinimumHeight(166)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(7)
        layout.addWidget(_label("运行日志", "inferenceCardTitle"))
        self.log_widget = QTextEdit()
        self.log_widget.setObjectName("inferenceLog")
        self.log_widget.setReadOnly(True)
        self.log_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Ignored
        )
        layout.addWidget(self.log_widget, 1)
        return card

    def merge_strategy(self) -> str:
        value = self.strategy_box.currentData()
        return value if value in {"legacy", "rtc"} else "legacy"

    def set_selection(
        self,
        project_id: str,
        asset: CheckpointAsset,
        preview: dict[str, Any],
    ) -> None:
        strategy = self.merge_strategy()
        expected_preview = {
            "project_id": project_id,
            "asset_identity": asset.identity,
            "merge_strategy": strategy,
        }
        actual_preview = {
            key: preview.get(key) for key in expected_preview
        }
        if asset.project_id != project_id or actual_preview != expected_preview:
            raise InferenceStateError(
                "stale or cross-project inference preview does not match selection"
            )
        contract_sha256 = preview.get("selection_contract_sha256")
        if not isinstance(contract_sha256, str):
            raise InferenceStateError(
                "inference preview has no exact selection contract digest"
            )
        selection = InferenceSelection(
            project_id,
            asset.identity,
            strategy,
            contract_sha256,
        )
        capabilities = InferenceCapabilities.from_preview(preview)
        if self.runtime_adapter is not None and not self._adapter_matches_preview(
            self.runtime_adapter, preview
        ):
            if self.session.has_resources:
                raise InferenceStateError(
                    "unload the current runtime before selecting an incompatible adapter"
                )
            self.append_log(
                "已注销 runtime adapter：当前选择的实现指纹与已注册 adapter 不一致。"
            )
            self.runtime_adapter = None
        self.session.select(selection, capabilities)
        self.current_asset = asset
        self.current_preview = preview

        self.selection_value.setText(
            f"{asset.display_name}\n{asset.model_family} · {asset.short_digest}"
        )
        asset_root = asset.manifest_path.parent
        self.asset_status_badge.setText(
            ASSET_STATUS_LABELS.get(asset.status, asset.status)
        )
        self.asset_status_badge.setToolTip(
            f"不可变资产状态：{asset.status}"
        )
        self.asset_path_value.setText(
            f"…/assets/{asset.asset_id}"
        )
        self.asset_path_value.setToolTip(str(asset_root))
        self.selection_value.setToolTip(
            f"{asset.display_name}\n{asset.model_id}/{asset.asset_id}"
        )
        self.prompt_value.setText(asset.task_prompt)
        if asset.raw.get('contract', {}).get('experiment_scheme') == 'stage_prompt':
            from .hard_sft_contract import FLIP_PROMPT, PLACE_PROMPT
            self.prompt_value.setText(f"初始：{FLIP_PROMPT}\n面单连续3个新帧≥0.50后：{PLACE_PROMPT}\n每次新 Rollout 重置；本组输入三路原图。")
        contract = asset.raw.get("contract")
        contract = contract if isinstance(contract, dict) else {}
        camera_count = len(contract.get("camera_roles", ()))
        self.contract_value.setText(
            f"H={contract.get('action_horizon', 50)} · "
            f"control {contract.get('control_hz', 30)} Hz · "
            f"infer {contract.get('inference_hz', 3)} Hz · {camera_count} 路策略相机"
        )

        blockers = capabilities.blockers
        model_load_ready = bool(
            getattr(capabilities, "model_load_ready", False)
        )
        if blockers:
            translated = [_translate_blocker(item) for item in blockers]
            self.blocker_text.setText("\n".join(f"• {item}" for item in translated))
            self.blocker_count_badge.setText(f"{len(blockers)} 项待处理")
            if model_load_ready:
                self.status_text.setText(
                    f"模型可加载并执行离线推理；真机执行仍有 "
                    f"{len(blockers)} 项门控锁定。"
                )
            else:
                self.status_text.setText(
                    f"Checkpoint 可做离线检查；真实推理被 "
                    f"{len(blockers)} 项门控锁定。"
                )
            self._set_status_severity("blocked")
            self.safety_badge.setText(
                "仅模型服务可用" if model_load_ready else "真实推理安全锁定"
            )
        else:
            self.blocker_text.setText("• 所有已声明能力门控均已通过")
            self.blocker_count_badge.setText("全部通过")
            self.status_text.setText("配置门控通过；回位后点击「开始 Rollout」即运行，不再弹窗。")
            self._set_status_severity("ready")
            self.safety_badge.setText("等待操作员确认")

        key = (project_id, asset.identity, strategy)
        if key != self._selection_log_key:
            self.append_log(f"选择：{selection.display_identity}")
            self.append_log(
                "RTC 使用固定 H=50、d 初值 5；当前仅离线协议检查。"
                if strategy == "rtc"
                else "Legacy 保留非 RTC 基线语义。"
            )
            self._selection_log_key = key
        self._refresh_controls()

    def clear_selection(self) -> None:
        if self.session.has_resources:
            return
        try:
            self.session.clear_selection()
        except InferenceStateError:
            return
        self.current_asset = None
        self.current_preview = None
        self._selection_log_key = None
        self.selection_value.setText("未选择 checkpoint")
        self.asset_status_badge.setText("等待选择")
        self.asset_status_badge.setToolTip("")
        self.asset_path_value.setText("选择后显示唯一资产目录")
        self.asset_path_value.setToolTip("")
        self.selection_value.setToolTip("")
        self.prompt_value.setText("选择 checkpoint 后显示密封 Prompt。")
        self.contract_value.setText("H=50 · control 30 Hz · infer 3 Hz")
        self.blocker_text.setText("选择 checkpoint 后显示。")
        self.blocker_count_badge.setText("等待检查")
        self.status_text.setText("请在左侧选择 checkpoint。")
        self._set_status_severity("neutral")
        self.safety_badge.setText("真实推理安全锁定")
        self._refresh_controls()

    def record_offline_manifest(self, path: Path) -> None:
        self.append_log(f"离线检查清单已创建：{path}")
        capabilities = self.session.capabilities
        if capabilities is not None and capabilities.blockers:
            self.status_text.setText(
                f"离线检查完成；真实推理仍有 {len(capabilities.blockers)} 项门控锁定，"
                "未访问 server、相机、CAN 或机器人。"
            )
            self._set_status_severity("blocked")
        else:
            self.status_text.setText(
                "离线检查完成；未访问 server、相机、CAN 或机器人。"
            )
            self._set_status_severity("ready")

    def record_error(self, message: str) -> None:
        self.append_log(f"错误：{message}")
        self.status_text.setText(f"错误：{message}")
        self._set_status_severity("error")

    def record_runtime_status(
        self,
        message: str,
        *,
        severity: str = "neutral",
    ) -> None:
        """Show one model-server lifecycle update without implying robot readiness."""

        self.append_log(message)
        self.status_text.setText(message)
        self._set_status_severity(severity)

    def _set_status_severity(self, severity: str) -> None:
        _set_dynamic_property(self.status_frame, "severity", severity)
        style = self.status_text.style()
        style.unpolish(self.status_text)
        style.polish(self.status_text)
        self.status_text.update()

    def register_runtime_adapter(self, adapter: InferenceRuntimeAdapter) -> None:
        if self.session.has_resources:
            raise InferenceStateError(
                "cannot replace the runtime adapter while resources are active"
            )
        if self.current_preview is None:
            raise InferenceStateError(
                "select and revalidate an exact checkpoint before registering runtime"
            )
        if not self._adapter_matches_preview(adapter, self.current_preview):
            raise InferenceStateError(
                "runtime adapter identity or implementation fingerprint mismatch"
            )
        self.runtime_adapter = adapter
        self.append_log(f"已注册推理适配器：{adapter.adapter_id}")
        self._refresh_controls()

    def release_runtime_adapter(
        self, adapter: InferenceRuntimeAdapter | None = None
    ) -> None:
        """Forget an idle model-server owner after verified cleanup."""

        if self.session.has_resources:
            raise InferenceStateError(
                "cannot release the runtime adapter while resources are active"
            )
        if adapter is not None and self.runtime_adapter is not adapter:
            raise InferenceStateError("runtime adapter owner changed during cleanup")
        self.runtime_adapter = None
        self._refresh_controls()

    @staticmethod
    def _adapter_matches_preview(
        adapter: InferenceRuntimeAdapter,
        preview: dict[str, Any],
    ) -> bool:
        contract = preview.get("runtime_contract")
        if not isinstance(contract, dict):
            return False
        strategy = contract.get("strategy")
        expected = (
            contract.get("adapter_id"),
            contract.get("implementation_sha256"),
            contract.get("strategy_adapter_id"),
            contract.get("strategy_implementation_sha256"),
        )
        if strategy not in {"legacy", "rtc"} or not all(
            isinstance(item, str) and item for item in expected
        ):
            return False
        try:
            strategy_adapter_id, strategy_digest = adapter.strategy_fingerprint(
                strategy
            )
        except Exception:
            return False
        return (
            adapter.adapter_id,
            adapter.implementation_sha256,
            strategy_adapter_id,
            strategy_digest,
        ) == expected

    def refresh_session_state(self) -> None:
        """Apply a completed coordinator transition to widgets and outer locks."""

        self._refresh_controls()

    def shutdown_runtime(self) -> bool:
        if not self.session.has_resources:
            return True
        if self.runtime_adapter is None:
            self.record_error("推理资源状态非空，但没有可执行 shutdown 的 runtime adapter")
            return False
        try:
            self.session.begin_shutdown()
        except InferenceStateError as exc:
            self.record_error(str(exc))
            self._refresh_controls()
            return False
        self._refresh_controls()
        try:
            self.runtime_adapter.shutdown()
        except Exception as exc:
            self.session.fail_operation(f"shutdown failed: {exc}")
            self.record_error(str(exc))
            self._refresh_controls()
            return False
        self.session.finish_shutdown()
        self.append_log("推理 client/server 已关闭，资源锁已释放。")
        self._refresh_controls()
        return True

    def append_log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_widget.append(f"[{timestamp}] {message.rstrip()}")
        document = self.log_widget.document()
        while document.blockCount() > 1000:
            cursor = self.log_widget.textCursor()
            cursor.movePosition(cursor.Start)
            cursor.select(cursor.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()
        self.log_widget.moveCursor(self.log_widget.textCursor().End)

    def _refresh_controls(self) -> None:
        state = self.session.buttons
        runtime_owner_present = self.runtime_adapter is not None
        runtime_registered = bool(
            runtime_owner_present
            and self.current_preview is not None
            and self._adapter_matches_preview(
                self.runtime_adapter, self.current_preview
            )
        )
        self.strategy_box.setEnabled(state.strategy_selector_enabled)
        self.offline_check_button.setEnabled(state.offline_check_enabled)
        loaded_selection = self.session.loaded_selection
        selected = self.session.selection
        loaded_mismatch = bool(
            loaded_selection is not None and loaded_selection != selected
        )
        # The coordinator constructs and fingerprint-checks a real adapter on
        # click.  This keeps selecting a checkpoint cheap while preserving the
        # exact implementation gate before begin_load().
        self.load_button.setEnabled(
            state.load_enabled
            and not loaded_mismatch
            and (runtime_registered or not runtime_owner_present)
        )
        # Cleanup/stop controls belong to the adapter that already owns live
        # resources.  A later preview drift must fail closed for new actions,
        # but must never remove the operator's recovery path.
        self.unload_button.setEnabled(
            state.unload_enabled and runtime_owner_present
        )
        self.restore_button.setEnabled(state.restore_enabled and runtime_registered)
        self.start_button.setEnabled(state.start_enabled and runtime_registered)
        self.stop_button.setEnabled(state.stop_enabled and runtime_owner_present)
        self.takeover_button.setEnabled(state.takeover_enabled and runtime_registered)
        self.finish_takeover_button.setEnabled(
            state.finish_takeover_enabled and runtime_owner_present
        )

        if self.session.server_state is ServerState.UNKNOWN:
            self.loaded_badge.setText("资源状态：未知")
            self.loaded_badge.setToolTip("必须执行 runtime shutdown，禁止切换项目")
            _set_dynamic_property(self.loaded_badge, "loaded", "unknown")
        elif self.session.loaded_selection is None:
            self.loaded_badge.setText("已加载：无")
            self.loaded_badge.setToolTip("")
            _set_dynamic_property(self.loaded_badge, "loaded", "false")
        else:
            full_identity = self.session.loaded_selection.asset_identity
            short_identity = full_identity.rsplit("/", 1)[-1]
            self.loaded_badge.setText(
                f"已加载：{short_identity[:30]}"
            )
            self.loaded_badge.setToolTip(full_identity)
            _set_dynamic_property(self.loaded_badge, "loaded", "true")

        blockers = ()
        model_load_blockers = ()
        if self.session.capabilities is not None:
            blockers = self.session.capabilities.blockers
            model_load_blockers = tuple(
                getattr(
                    self.session.capabilities,
                    "model_load_blockers",
                    (),
                )
            )
        real_tooltip = "\n".join(_translate_blocker(item) for item in blockers)
        if loaded_mismatch:
            load_tooltip = "请先卸载已加载的 checkpoint，再加载当前选择。"
        elif model_load_blockers:
            load_tooltip = "\n".join(
                _translate_blocker(item) for item in model_load_blockers
            )
        elif state.load_enabled:
            load_tooltip = (
                "完整 SHA-256 校验模型、norm_stats 与 metadata 后，"
                "启动 loopback server 并执行合成输入预检；不访问硬件。"
            )
        else:
            load_tooltip = real_tooltip
        self.load_button.setToolTip(load_tooltip)
        for button in (
            self.restore_button,
            self.start_button,
            self.takeover_button,
        ):
            button.setToolTip(real_tooltip)
        self.interlock_changed.emit()
