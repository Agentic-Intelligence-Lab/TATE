from __future__ import annotations

import queue
import sys
import threading
from typing import Any, Callable

from PyQt5.QtCore import QSize, QTimer, Qt
from PyQt5.QtGui import QCloseEvent, QFont
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .errors import PlatformError
from .inference_qt_panel import ASSET_STATUS_LABELS, InferencePanel
from .paths import WorkspacePaths
from .registry import ProjectRegistry


APP_STYLE = """
QMainWindow, QWidget#appRoot {
    background: #F4F7FB;
    color: #17233C;
}
QLabel {
    font-family: "Noto Sans CJK SC";
}
QLabel#appTitle {
    color: #17233C;
    font-size: 27px;
    font-weight: 700;
}
QLabel#appSubtitle {
    color: #6B7890;
    font-size: 11px;
}
QLabel#headerBadge {
    background: #17233C;
    color: #F8FAFC;
    border: 1px solid #17233C;
    border-radius: 15px;
    padding: 8px 15px;
    font-size: 10px;
    font-weight: 700;
}
QFrame#sidebar, QFrame#contentCard {
    background: #FFFFFF;
    border: 1px solid #DDE4EE;
    border-radius: 18px;
}
QLabel#stepNumber {
    background: #0E8A73;
    color: white;
    border-radius: 11px;
    min-width: 22px;
    max-width: 22px;
    min-height: 22px;
    max-height: 22px;
    font-size: 11px;
    font-weight: 700;
}
QLabel#stepTitle {
    color: #17233C;
    font-size: 14px;
    font-weight: 700;
}
QLabel#sectionEyebrow {
    color: #0E8A73;
    font-size: 10px;
    font-weight: 700;
}
QLabel#contentTitle {
    color: #17233C;
    font-size: 23px;
    font-weight: 700;
}
QLabel#contentSubtitle, QLabel#mutedText {
    color: #6B7890;
    font-size: 11px;
}
QComboBox {
    min-height: 42px;
    background: #F8FAFC;
    color: #17233C;
    border: 1px solid #D8E0EB;
    border-radius: 10px;
    padding: 0 13px;
    font-size: 12px;
    font-weight: 600;
}
QComboBox:hover, QComboBox:focus {
    border: 1px solid #0E8A73;
    background: #FFFFFF;
}
QComboBox::drop-down {
    width: 32px;
    background: transparent;
    border: none;
}
QComboBox:disabled {
    color: #94A0B2;
    background: #EEF2F7;
}
QComboBox QAbstractItemView {
    background: #FFFFFF;
    color: #17233C;
    border: 1px solid #D8E0EB;
    selection-background-color: #E7F6F2;
    selection-color: #075E4F;
    padding: 6px;
}
QListWidget#categoryList {
    background: transparent;
    border: none;
    outline: none;
    padding: 0;
}
QListWidget#categoryList::item {
    background: #F8FAFC;
    color: #17233C;
    border: 1px solid #DDE4EE;
    border-radius: 12px;
    padding: 11px 14px;
    margin: 0 0 8px 0;
    font-size: 12px;
    font-weight: 600;
}
QListWidget#categoryList::item:hover {
    background: #F0F9F7;
    border: 1px solid #A8D8CD;
}
QListWidget#categoryList::item:selected {
    background: #E7F6F2;
    color: #075E4F;
    border: 2px solid #0E8A73;
}
QFrame#tipCard {
    background: #F0F9F7;
    border: 1px solid #CDEBE4;
    border-radius: 12px;
}
QLabel#tipTitle {
    color: #08715E;
    font-size: 11px;
    font-weight: 700;
}
QFrame#statCard, QFrame#detailCard, QFrame#shortcutCard {
    background: #F8FAFC;
    border: 1px solid #E1E7F0;
    border-radius: 12px;
}
QLabel#statValue {
    color: #17233C;
    font-size: 17px;
    font-weight: 700;
}
QLabel#statLabel, QLabel#detailLabel {
    color: #78859A;
    font-size: 10px;
    font-weight: 600;
}
QLabel#detailValue {
    color: #17233C;
    font-size: 12px;
    font-weight: 500;
}
QLabel#pathValue {
    background: #EEF3F8;
    color: #334E68;
    border-radius: 7px;
    padding: 10px 12px;
    font-family: "Noto Sans Mono CJK SC";
    font-size: 10px;
}
QLabel#shortcutKey {
    background: #17233C;
    color: white;
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#shortcutText {
    color: #64748B;
    font-size: 10px;
}
QPushButton {
    min-height: 43px;
    border-radius: 9px;
    padding: 0 18px;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#primaryButton {
    min-height: 52px;
    background: #0E8A73;
    color: white;
    border: 1px solid #0E8A73;
}
QPushButton#primaryButton:hover {
    background: #08715E;
}
QPushButton#primaryButton:pressed {
    background: #065B4D;
}
QPushButton#primaryButton:disabled {
    background: #E7ECF2;
    color: #8C98AA;
    border: 1px solid #DDE4EC;
}
QPushButton#secondaryButton {
    background: #FFFFFF;
    color: #334E68;
    border: 1px solid #CDD7E4;
}
QPushButton#secondaryButton:hover {
    background: #F0F9F7;
    border: 1px solid #0E8A73;
}
QLabel#readyBadge {
    border-radius: 12px;
    padding: 6px 11px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#readyBadge[ready="true"] {
    background: #E7F6F2;
    color: #08715E;
}
QLabel#readyBadge[ready="false"] {
    background: #EEF2F7;
    color: #748197;
}
QFrame#statusBar {
    background: #FFFFFF;
    border: 1px solid #DDE4EE;
    border-radius: 10px;
}
QLabel#statusDot {
    color: #0E8A73;
    font-size: 15px;
}
QLabel#statusText {
    color: #5F6F86;
    font-size: 11px;
}
QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #BBC6D5;
    min-height: 28px;
    border-radius: 3px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


def apply_app_theme(app: QApplication) -> None:
    """Apply the same theme for CLI launch, tests, and direct window previews."""

    app.setFont(QFont("Noto Sans CJK SC", 10))
    app.setStyleSheet(APP_STYLE)


CATEGORY_HINTS = {
    "hard_package": "纸箱、塑料盒等形状稳定的硬质包裹",
    "soft_package": "快递袋、软包装等易变形包裹",
    "mixed_package": "从硬包裹与软包裹混合场景中夹取",
}

TASK_TEXTS = {
    "hard_package": "夹取一个硬质包裹，并完成一条人工示教记录。",
    "soft_package": "夹取一个软质包裹，并完成一条人工示教记录。",
    "mixed_package": "从硬、软包裹混合场景中夹取一个包裹。",
}

PROJECT_NAMES = {
    "logistics": "物流分拣",
}

CAMERA_NAMES = {
    "head": "头部相机",
    "left_wrist": "左腕相机",
    "right_wrist": "右腕相机",
    "front_view": "正面相机",
}

CHECKPOINT_TASK_NAMES = {
    "hard_package": "硬包裹策略",
    "soft_package": "软包裹策略",
    "mixed_package": "混合包裹策略",
}

MODEL_FAMILY_NAMES = {
    "pi05_base": "PI0.5 SFT",
}


def _label(text: str, object_name: str) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(object_name)
    return widget


class ControlCenter(QMainWindow):
    """One project-first entry point for collection, inference, and post-training."""

    def __init__(
        self,
        *,
        inference_adapter_factory: (
            Callable[[ProjectRegistry, Callable[[str], None]], Any] | None
        ) = None,
    ) -> None:
        super().__init__()
        app = QApplication.instance()
        if app is not None:
            apply_app_theme(app)
        self.registry = ProjectRegistry(WorkspacePaths.discover())
        self.projects = self.registry.list_projects(include_disabled=True)
        self.project_by_id = {project.project_id: project for project in self.projects}
        self.asset_by_identity: dict[str, Any] = {}
        self.inference_assets_by_task: dict[str, tuple[Any, ...]] = {}
        self.method_by_id: dict[str, Any] = {}
        self.current_preview: dict[str, Any] | None = None
        self._inference_adapter_factory = inference_adapter_factory
        self.inference_results: queue.Queue[
            tuple[str, Any, Any, Any, BaseException | None, bool]
        ] = queue.Queue()
        self.inference_log_messages: queue.Queue[str] = queue.Queue()
        self.inference_worker_active = False
        self.inference_worker: threading.Thread | None = None
        self._close_after_inference_shutdown = False
        self.inference_poll_timer = QTimer(self)
        self.inference_poll_timer.setInterval(50)
        self.inference_poll_timer.timeout.connect(self._poll_inference_result)
        self.active_workflow = False
        self.workflow_results: queue.Queue[
            tuple[str, str, int, BaseException | None]
        ] = queue.Queue()
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(200)
        self.poll_timer.timeout.connect(self._poll_workflow_result)
        self._build()
        self._load_projects()

    def _build(self) -> None:
        self.setWindowTitle("Chenjiahui · 统一机器人工作台")
        self.resize(1240, 840)
        self.setMinimumSize(1100, 720)

        root = QWidget()
        root.setObjectName("appRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(22, 18, 22, 16)
        root_layout.setSpacing(14)
        self.setCentralWidget(root)

        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title_stack.setSpacing(2)
        title_stack.addWidget(_label("统一机器人工作台", "appTitle"))
        title_stack.addWidget(
            _label("数据采集 · 策略推理 · 后训练，一套入口完成全流程。", "appSubtitle")
        )
        header.addLayout(title_stack)
        header.addStretch(1)
        header_badge = _label("PROJECT CONTROL  ·  SAFE MODE", "headerBadge")
        header_badge.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        header.addWidget(header_badge, 0, Qt.AlignTop | Qt.AlignRight)
        root_layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._build_sidebar())
        self.content_stack = QStackedWidget()
        self.workflow_panel = self._build_collection_panel()
        self.inference_panel = InferencePanel()
        self.inference_panel.offline_check_requested.connect(
            self._prepare_inference_mock_selected
        )
        self.inference_panel.strategy_changed.connect(
            lambda: self._render_selection(self.category_list.currentItem())
        )
        self.inference_panel.action_requested.connect(
            self._dispatch_inference_action
        )
        self.inference_panel.interlock_changed.connect(
            self._apply_inference_interlocks
        )
        self.content_stack.addWidget(self.workflow_panel)
        self.content_stack.addWidget(self.inference_panel)
        self.content_stack.setCurrentWidget(self.workflow_panel)
        body.addWidget(self.content_stack, 1)
        root_layout.addLayout(body, 1)

        status_bar = QFrame()
        status_bar.setObjectName("statusBar")
        status_layout = QHBoxLayout(status_bar)
        status_layout.setContentsMargins(13, 6, 13, 6)
        status_layout.setSpacing(8)
        status_layout.addWidget(_label("●", "statusDot"))
        self.status_label = _label("请选择一个项目。", "statusText")
        status_layout.addWidget(self.status_label, 1)
        root_layout.addWidget(status_bar)

    def _step_heading(self, number: str, title: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(9)
        number_label = _label(number, "stepNumber")
        number_label.setAlignment(Qt.AlignCenter)
        row.addWidget(number_label)
        row.addWidget(_label(title, "stepTitle"))
        row.addStretch(1)
        return row

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(360)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(20, 20, 20, 18)
        layout.setSpacing(9)

        layout.addLayout(self._step_heading("1", "选择项目"))
        layout.addSpacing(3)
        self.project_box = QComboBox()
        self.project_box.currentIndexChanged.connect(self._sync_categories)
        layout.addWidget(self.project_box)
        layout.addSpacing(13)

        layout.addLayout(self._step_heading("2", "选择功能"))
        self.workflow_box = QComboBox()
        self.workflow_box.addItem("数据采集", "human_collect")
        self.workflow_box.addItem("策略推理", "inference")
        self.workflow_box.addItem("后训练", "post_training")
        self.workflow_box.currentIndexChanged.connect(self._sync_categories)
        layout.addWidget(self.workflow_box)
        layout.addSpacing(13)

        self.option_heading = self._step_heading("3", "选择数据类别")
        layout.addLayout(self.option_heading)
        self.option_note = _label("每一种类别都会保存到独立的数据目录。", "mutedText")
        self.option_note.setWordWrap(True)
        layout.addWidget(self.option_note)
        self.category_list = QListWidget()
        self.category_list.setObjectName("categoryList")
        self.category_list.setSpacing(0)
        self.category_list.setUniformItemSizes(True)
        self.category_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.category_list.currentItemChanged.connect(self._render_selection)
        layout.addWidget(self.category_list, 1)

        self.inference_method_frame = QFrame()
        self.inference_method_frame.setObjectName("detailCard")
        method_layout = QHBoxLayout(self.inference_method_frame)
        method_layout.setContentsMargins(14, 10, 14, 10)
        method_layout.addWidget(_label("实验方法", "detailLabel"))
        self.inference_method_box = QComboBox()
        self.inference_method_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.inference_method_box.setMinimumContentsLength(12)
        self.inference_method_box.currentIndexChanged.connect(
            lambda _index: self._render_selection(self.category_list.currentItem())
        )
        method_layout.addWidget(self.inference_method_box, 1)
        self.inference_method_frame.setVisible(False)
        layout.addWidget(self.inference_method_frame)

        self.variant_frame = QFrame()
        self.variant_frame.setObjectName("detailCard")
        variant_layout = QHBoxLayout(self.variant_frame)
        variant_layout.setContentsMargins(14, 10, 14, 10)
        self.variant_label = _label("推理策略", "detailLabel")
        variant_layout.addWidget(self.variant_label)
        self.variant_box = QComboBox()
        self.variant_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.variant_box.setMinimumContentsLength(10)
        self.variant_box.currentIndexChanged.connect(
            lambda _index: self._render_selection(self.category_list.currentItem())
        )
        variant_layout.addWidget(self.variant_box, 1)
        self.variant_frame.setVisible(False)
        layout.addWidget(self.variant_frame)

        tip = QFrame()
        tip.setObjectName("tipCard")
        tip_layout = QVBoxLayout(tip)
        tip_layout.setContentsMargins(14, 12, 14, 12)
        tip_layout.setSpacing(4)
        self.tip_title = _label("自动分类保存", "tipTitle")
        tip_layout.addWidget(self.tip_title)
        self.tip_text = _label(
            "这里仅负责选择“采什么”。进入数采页面后，操作方式和原来保持一致。",
            "mutedText",
        )
        self.tip_text.setWordWrap(True)
        tip_layout.addWidget(self.tip_text)
        layout.addWidget(tip)

        self.validate_button = QPushButton("检查工作区配置")
        self.validate_button.setObjectName("secondaryButton")
        self.validate_button.clicked.connect(self._validate)
        layout.addWidget(self.validate_button)
        return sidebar

    def _build_collection_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("contentCard")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(27, 24, 27, 24)
        layout.setSpacing(15)

        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title_stack.setSpacing(2)
        self.section_eyebrow = _label("本次采集", "sectionEyebrow")
        title_stack.addWidget(self.section_eyebrow)
        self.content_title = _label("选择一种数据类别", "contentTitle")
        self.content_subtitle = _label(
            "左侧选择后，这里会显示本次采集信息。",
            "contentSubtitle",
        )
        self.content_subtitle.setWordWrap(True)
        title_stack.addWidget(self.content_title)
        title_stack.addWidget(self.content_subtitle)
        header.addLayout(title_stack, 1)
        self.ready_badge = _label("等待选择", "readyBadge")
        self.ready_badge.setAlignment(Qt.AlignCenter)
        self._set_ready_badge("等待选择", ready=False)
        header.addWidget(self.ready_badge, 0, Qt.AlignTop)
        layout.addLayout(header)

        stats = QGridLayout()
        stats.setHorizontalSpacing(10)
        stats.setVerticalSpacing(10)
        self.camera_stat, self.camera_stat_value, self.camera_stat_label = self._stat_card("相机", "—")
        self.size_stat, self.size_stat_value, self.size_stat_label = self._stat_card("画面尺寸", "—")
        self.fps_stat, self.fps_stat_value, self.fps_stat_label = self._stat_card("采集帧率", "—")
        self.episode_stat, self.episode_stat_value, self.episode_stat_label = self._stat_card("计划上限", "—")
        stats.addWidget(self.camera_stat, 0, 0)
        stats.addWidget(self.size_stat, 0, 1)
        stats.addWidget(self.fps_stat, 0, 2)
        stats.addWidget(self.episode_stat, 0, 3)
        layout.addLayout(stats)

        detail_card = QFrame()
        detail_card.setObjectName("detailCard")
        detail_grid = QGridLayout(detail_card)
        detail_grid.setContentsMargins(18, 16, 18, 16)
        detail_grid.setHorizontalSpacing(18)
        detail_grid.setVerticalSpacing(11)

        detail_grid.addWidget(_label("本次任务", "detailLabel"), 0, 0)
        self.task_value = _label("请选择数据类别", "detailValue")
        self.task_value.setWordWrap(True)
        detail_grid.addWidget(self.task_value, 1, 0, 1, 2)

        self.camera_detail_label = _label("采集相机", "detailLabel")
        detail_grid.addWidget(self.camera_detail_label, 2, 0)
        self.camera_value = _label("—", "detailValue")
        self.camera_value.setWordWrap(True)
        detail_grid.addWidget(self.camera_value, 3, 0, 1, 2)

        self.dataset_detail_label = _label("数据集名称", "detailLabel")
        detail_grid.addWidget(self.dataset_detail_label, 4, 0)
        self.dataset_value = _label("—", "detailValue")
        self.dataset_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail_grid.addWidget(self.dataset_value, 5, 0, 1, 2)

        self.path_detail_label = _label("保存位置", "detailLabel")
        detail_grid.addWidget(self.path_detail_label, 6, 0)
        self.path_value = _label("选择类别后自动生成独立目录", "pathValue")
        self.path_value.setWordWrap(True)
        self.path_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail_grid.addWidget(self.path_value, 7, 0, 1, 2)
        detail_grid.setColumnStretch(0, 1)
        detail_grid.setColumnStretch(1, 1)
        layout.addWidget(detail_card, 1)

        shortcut_card = QFrame()
        shortcut_card.setObjectName("shortcutCard")
        self.shortcut_card = shortcut_card
        shortcut_layout = QHBoxLayout(shortcut_card)
        shortcut_layout.setContentsMargins(14, 9, 14, 9)
        shortcut_layout.setSpacing(9)
        shortcut_layout.addWidget(_label("进入数采页面后", "shortcutText"))
        for key, description in (
            ("Space", "开始 / 停止"),
            ("Backspace", "重录"),
            ("Esc", "退出"),
        ):
            shortcut_layout.addWidget(_label(key, "shortcutKey"))
            shortcut_layout.addWidget(_label(description, "shortcutText"))
        shortcut_layout.addStretch(1)
        layout.addWidget(shortcut_card)

        self.run_button = QPushButton("请先选择数据类别")
        self.run_button.setObjectName("primaryButton")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._launch_selected)
        layout.addWidget(self.run_button)
        return panel

    def _stat_card(self, title: str, value: str) -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("statCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(13, 10, 13, 10)
        layout.setSpacing(1)
        value_label = _label(value, "statValue")
        layout.addWidget(value_label)
        title_label = _label(title, "statLabel")
        layout.addWidget(title_label)
        return card, value_label, title_label

    def _load_projects(self) -> None:
        self.project_box.blockSignals(True)
        self.project_box.clear()
        for project in self.projects:
            display_name = PROJECT_NAMES.get(project.project_id, project.display_name)
            self.project_box.addItem(
                f"{display_name}  ·  {project.project_id}",
                project.project_id,
            )
        self.project_box.blockSignals(False)
        if not self.projects:
            self.project_box.setEnabled(False)
            self.category_list.setEnabled(False)
            self.validate_button.setEnabled(False)
            self.status_label.setText("尚未注册数据采集项目。")
            return
        self._sync_categories()

    def _project_id(self) -> str | None:
        value = self.project_box.currentData()
        return value if isinstance(value, str) and value else None

    def _workflow_id(self) -> str:
        value = self.workflow_box.currentData()
        return value if isinstance(value, str) and value else "human_collect"

    def _sync_categories(self, _index: int | None = None) -> None:
        self._restore_active_inference_outer_selection()
        if not self.inference_panel.session.has_resources:
            self.current_preview = None
        self.category_list.blockSignals(True)
        self.category_list.clear()
        self.asset_by_identity = {}
        self.inference_assets_by_task = {}
        self.method_by_id = {}
        project_id = self._project_id()
        project = self.project_by_id.get(project_id) if project_id else None
        workflow_id = self._workflow_id()
        self.content_stack.setCurrentWidget(
            self.inference_panel if workflow_id == "inference" else self.workflow_panel
        )
        stat_labels = {
            "human_collect": ("相机", "画面尺寸", "采集帧率", "计划上限"),
            "inference": ("输入相机", "模型系列", "控制频率", "训练步数"),
            "post_training": ("训练方式", "执行环境", "运行状态", "数据 release"),
        }.get(workflow_id, ("相机", "画面尺寸", "采集帧率", "计划上限"))
        for widget, text in zip(
            (
                self.camera_stat_label,
                self.size_stat_label,
                self.fps_stat_label,
                self.episode_stat_label,
            ),
            stat_labels,
        ):
            widget.setText(text)
        detail_labels = {
            "human_collect": ("采集相机", "数据集名称", "保存位置"),
            "inference": ("输入相机", "资产标识", "资产目录"),
            "post_training": ("训练状态", "数据集 release", "计划目录"),
        }.get(workflow_id, ("采集相机", "数据集名称", "保存位置"))
        for widget, text in zip(
            (self.camera_detail_label, self.dataset_detail_label, self.path_detail_label),
            detail_labels,
        ):
            widget.setText(text)
        option_title = self.option_heading.itemAt(1).widget()
        if isinstance(option_title, QLabel):
            option_title.setText(
                {
                    "human_collect": "选择数据类别",
                    "inference": "选择任务类型",
                    "post_training": "选择后训练方法",
                }.get(workflow_id, "选择选项")
            )
        self.variant_box.blockSignals(True)
        self.variant_box.clear()
        self.variant_box.setEnabled(True)
        self.inference_method_box.blockSignals(True)
        self.inference_method_box.clear()
        self.inference_method_box.blockSignals(False)
        self.inference_method_frame.setVisible(workflow_id == "inference")
        if workflow_id == "human_collect" and project is not None and project.collection is not None:
            self.option_note.setText("每一种类别都会保存到独立的数据目录。")
            self.tip_title.setText("自动分类保存")
            self.tip_text.setText(
                "这里只负责选择“采什么”。进入数采页面后，操作方式和原来保持一致。"
            )
            self.variant_frame.setVisible(False)
            self.shortcut_card.setVisible(True)
            self.section_eyebrow.setText("本次采集")
            for collection_type in project.collection.types:
                item = QListWidgetItem(collection_type.display_name)
                item.setData(Qt.UserRole, collection_type.type_id)
                item.setSizeHint(QSize(0, 64))
                self.category_list.addItem(item)
            self.category_list.setEnabled(True)
        elif workflow_id == "inference" and project is not None:
            from .checkpoint_assets import list_checkpoint_assets

            self.option_note.setText(
                "先选任务，再选实验方法，最后选择该方法的 checkpoint 步数。"
            )
            self.tip_title.setText("RISE 编排 · 当前项目配置")
            self.tip_text.setText(
                "每个训练步数独立登记；Rollout 会固定记录所选 step、资产 ID 与哈希。"
            )
            self.variant_label.setText("Checkpoint 步数")
            self.variant_frame.setVisible(True)
            self.shortcut_card.setVisible(False)
            self.section_eyebrow.setText("本次推理配置")
            try:
                assets = list_checkpoint_assets(self.registry.paths, project.project_id)
            except (PlatformError, OSError, ValueError) as exc:
                self.status_label.setText(f"Checkpoint 目录校验失败：{exc}")
                assets = ()
            self.asset_by_identity = {asset.identity: asset for asset in assets}
            grouped: dict[str, list[Any]] = {}
            for asset in assets:
                grouped.setdefault(asset.task_type_id, []).append(asset)
            self.inference_assets_by_task = {
                task_type_id: tuple(
                    sorted(
                        task_assets,
                        key=lambda item: (-item.global_step, item.identity),
                    )
                )
                for task_type_id, task_assets in grouped.items()
            }
            task_order = []
            if project.collection is not None:
                task_order.extend(item.type_id for item in project.collection.types)
            task_order.extend(
                task_type_id
                for task_type_id in sorted(self.inference_assets_by_task)
                if task_type_id not in task_order
            )
            for task_type_id in task_order:
                task_assets = self.inference_assets_by_task.get(task_type_id, ())
                if not task_assets:
                    continue
                task_name = CHECKPOINT_TASK_NAMES.get(
                    task_type_id, task_type_id
                )
                method_count = len({asset.model_id for asset in task_assets})
                item = QListWidgetItem(
                    f"{task_name}\n"
                    f"{method_count} 种方法  ·  {len(task_assets)} 个 checkpoint"
                )
                item.setData(Qt.UserRole, task_type_id)
                item.setToolTip(
                    "\n".join(
                        f"step {asset.global_step:,} · {asset.identity}"
                        for asset in task_assets
                    )
                )
                item.setSizeHint(QSize(0, 84))
                self.category_list.addItem(item)
            self.category_list.setEnabled(bool(assets))
        elif workflow_id == "post_training" and project is not None:
            from .checkpoint_assets import list_checkpoint_assets
            from .workflow_plans import list_post_training_methods

            self.option_note.setText("选择后训练方法，再指定一个不可变起始 checkpoint。")
            self.tip_title.setText("配置驱动")
            self.tip_text.setText(
                "新增方法通过 profile 注册；当前只创建计划，不会在 Piper 启动训练。"
            )
            self.variant_label.setText("起始 checkpoint")
            self.variant_frame.setVisible(True)
            self.shortcut_card.setVisible(False)
            self.section_eyebrow.setText("本次后训练计划")
            try:
                assets = list_checkpoint_assets(self.registry.paths, project.project_id)
                methods = list_post_training_methods(self.registry)
            except (PlatformError, OSError, ValueError) as exc:
                self.status_label.setText(f"后训练配置校验失败：{exc}")
                assets, methods = (), ()
            self.asset_by_identity = {asset.identity: asset for asset in assets}
            self.method_by_id = {method.profile_id: method for method in methods}
            for asset in assets:
                self.variant_box.addItem(asset.display_name, asset.identity)
            for method in methods:
                item = QListWidgetItem(str(method.raw.get("display_name", method.profile_id)))
                item.setData(Qt.UserRole, method.profile_id)
                item.setSizeHint(QSize(0, 64))
                self.category_list.addItem(item)
            self.category_list.setEnabled(bool(methods and assets))
        else:
            self.category_list.setEnabled(False)
            self.shortcut_card.setVisible(False)
        self.variant_box.blockSignals(False)
        active_inference_item = None
        active_selection = self.inference_panel.session.selection
        if (
            workflow_id == "inference"
            and self.inference_panel.session.has_resources
            and active_selection is not None
        ):
            active_asset = self.asset_by_identity.get(active_selection.asset_identity)
            if active_asset is not None:
                for row in range(self.category_list.count()):
                    item = self.category_list.item(row)
                    if item.data(Qt.UserRole) == active_asset.task_type_id:
                        self.category_list.setCurrentRow(row)
                        active_inference_item = item
                        self._sync_inference_checkpoint_variants(
                            active_asset.task_type_id,
                            preferred_identity=active_selection.asset_identity,
                        )
                        break
        else:
            self.category_list.setCurrentRow(-1)
            self.category_list.clearSelection()
        self.category_list.blockSignals(False)
        if active_inference_item is None:
            self._show_empty_selection()
        if project is None:
            self.status_label.setText("请选择一个项目。")
        elif workflow_id == "human_collect" and project.collection is None:
            self.status_label.setText(f"项目 {project_id} 尚未配置数据采集类别。")
        elif workflow_id == "inference":
            self.status_label.setText(
                f"项目 {project_id} 已发现 {len(self.asset_by_identity)} 个 checkpoint。"
            )
        elif workflow_id == "post_training":
            self.status_label.setText(
                f"项目 {project_id} 已发现 {len(self.method_by_id)} 种后训练方法。"
            )
        else:
            self.status_label.setText(
                f"已进入 {project.display_name}，请选择本次要采集的数据类别。"
            )
        if active_inference_item is not None:
            self._render_inference_selection(active_inference_item)
        self._apply_inference_interlocks()

    def _restore_active_inference_outer_selection(self) -> None:
        selection = self.inference_panel.session.selection
        if not self.inference_panel.session.has_resources or selection is None:
            return
        project_index = self.project_box.findData(selection.project_id)
        workflow_index = self.workflow_box.findData("inference")
        self.project_box.blockSignals(True)
        self.workflow_box.blockSignals(True)
        if project_index >= 0:
            self.project_box.setCurrentIndex(project_index)
        if workflow_index >= 0:
            self.workflow_box.setCurrentIndex(workflow_index)
        self.project_box.blockSignals(False)
        self.workflow_box.blockSignals(False)

    def _apply_inference_interlocks(self) -> None:
        if self.active_workflow:
            self.project_box.setEnabled(False)
            self.workflow_box.setEnabled(False)
            self.category_list.setEnabled(False)
            if self._workflow_id() == "inference":
                self.variant_box.setEnabled(False)
                self.inference_method_box.setEnabled(False)
            return
        if (
            self.inference_panel.session.has_resources
            and self._workflow_id() != "inference"
        ):
            self.project_box.setEnabled(False)
            self.workflow_box.setEnabled(False)
            self.category_list.setEnabled(False)
            self.variant_box.setEnabled(False)
            self.inference_method_box.setEnabled(False)
            return
        if self._workflow_id() != "inference":
            return
        buttons = self.inference_panel.session.buttons
        self.project_box.setEnabled(buttons.project_selector_enabled)
        self.workflow_box.setEnabled(buttons.project_selector_enabled)
        self.category_list.setEnabled(
            bool(self.asset_by_identity) and buttons.checkpoint_selector_enabled
        )
        self.variant_box.setEnabled(
            bool(self.variant_box.count()) and buttons.checkpoint_selector_enabled
        )
        self.inference_method_box.setEnabled(
            bool(self.inference_method_box.count()) and buttons.checkpoint_selector_enabled
        )

    @staticmethod
    def _inference_method_label(model_id: str) -> str:
        return {
            "pi05_hard_overlay_rtc_replay40_v4_h20": "RTC H20 · 新增501条续训（40%回放）",
            "pi05_hard_overlay_rtc_replay20_v3_h20": "RTC H20 · 新增400条续训（20%回放）",
            "pi05_hard_overlay_rtc_replay20_h20": "RTC H20 · 20% 回放续训",
            "pi05_hard_overlay_rtc_latest1000_h20": "RTC H20 · 最新1000条重训（新norm）",
            "pi05_hard_c0002_baseline_h50": "普通 SFT · H50",
            "pi05_hard_c0002_overlay_h50": "头部 YOLO 画框 · H50",
            "pi05_hard_c0002_stage_prompt_h50": "YOLO 阶段 Prompt · H50",
            "pi05_hard_c0002_baseline_h30": "普通 SFT · H30",
            "pi05_logistics_hard_package_sft_v2": "旧版普通 SFT · H50",
        }.get(model_id, model_id)

    def _sync_inference_checkpoint_variants(
        self,
        task_type_id: str,
        *,
        preferred_identity: str | None = None,
    ) -> Any | None:
        """Task -> model/method -> step; grouping never changes asset paths/IDs."""

        assets = self.inference_assets_by_task.get(task_type_id, ())
        current_identity = preferred_identity or self.variant_box.currentData()
        preferred = self.asset_by_identity.get(preferred_identity)
        model_id = preferred.model_id if preferred is not None else self.inference_method_box.currentData()
        order = (
            "pi05_hard_c0002_baseline_h50", "pi05_hard_c0002_overlay_h50",
            "pi05_hard_c0002_stage_prompt_h50", "pi05_hard_c0002_baseline_h30",
            "pi05_logistics_hard_package_sft_v2",
        )
        models = sorted({a.model_id for a in assets},
                        key=lambda key: (order.index(key) if key in order else len(order), key))
        self.inference_method_box.blockSignals(True)
        self.inference_method_box.clear()
        for key in models:
            self.inference_method_box.addItem(self._inference_method_label(key), key)
            self.inference_method_box.setItemData(self.inference_method_box.count()-1, key, Qt.ToolTipRole)
        method_index = self.inference_method_box.findData(model_id)
        self.inference_method_box.setCurrentIndex(method_index if method_index >= 0 else 0)
        self.inference_method_box.blockSignals(False)
        model_id = self.inference_method_box.currentData()
        assets = tuple(sorted((a for a in assets if a.model_id == model_id),
                              key=lambda a: (-a.global_step, a.identity)))
        self.variant_box.blockSignals(True)
        self.variant_box.clear()
        for asset in assets:
            status_label = ASSET_STATUS_LABELS.get(asset.status, asset.status)
            self.variant_box.addItem(
                f"step {asset.global_step:,}  ·  {status_label}",
                asset.identity,
            )
            self.variant_box.setItemData(self.variant_box.count()-1,
                f"{asset.identity}\nSHA-256: {asset.model_sha256}\n{asset.manifest_path.parent}",
                Qt.ToolTipRole)
        selected_index = self.variant_box.findData(current_identity)
        self.variant_box.setCurrentIndex(selected_index if selected_index >= 0 else 0)
        self.variant_box.blockSignals(False)
        return self.asset_by_identity.get(self.variant_box.currentData())

    def _selected_inference_asset(self) -> Any | None:
        identity = self.variant_box.currentData()
        return self.asset_by_identity.get(identity)

    def _restore_inference_asset_selection(self, identity: str) -> bool:
        asset = self.asset_by_identity.get(identity)
        if asset is None:
            return False
        self.category_list.blockSignals(True)
        self.variant_box.blockSignals(True)
        restored = False
        for row in range(self.category_list.count()):
            item = self.category_list.item(row)
            if item.data(Qt.UserRole) == asset.task_type_id:
                self.category_list.setCurrentRow(row)
                self._sync_inference_checkpoint_variants(
                    asset.task_type_id,
                    preferred_identity=identity,
                )
                restored = True
                break
        self.variant_box.blockSignals(False)
        self.category_list.blockSignals(False)
        return restored

    def _selected_type_id(self) -> str | None:
        item = self.category_list.currentItem()
        if item is None:
            return None
        value = item.data(Qt.UserRole)
        return value if isinstance(value, str) and value else None

    def _show_empty_selection(self) -> None:
        self.current_preview = None
        workflow_id = self._workflow_id()
        if workflow_id == "inference":
            self.inference_panel.clear_selection()
        empty_states = {
            "human_collect": (
                "选择一种数据类别",
                "左侧选择后，这里会显示本次采集信息。",
                "请选择数据类别",
                "选择类别后自动生成独立目录",
                "请先选择数据类别",
            ),
            "inference": (
                "选择一个 checkpoint",
                "选择后可检查 Legacy 或 RTC Mock 配置。",
                "请选择不可变 checkpoint",
                "选择后显示唯一资产目录",
                "请先选择 checkpoint",
            ),
            "post_training": (
                "选择一种后训练方法",
                "选择后可创建不启动训练的计划清单。",
                "请选择后训练方法",
                "选择方法与起始 checkpoint 后显示计划目录",
                "请先选择后训练方法",
            ),
        }
        title, subtitle, task, path, button = empty_states.get(
            workflow_id, empty_states["human_collect"]
        )
        self.content_title.setText(title)
        self.content_subtitle.setText(subtitle)
        self.camera_stat_value.setText("—")
        self.size_stat_value.setText("—")
        self.fps_stat_value.setText("—")
        self.episode_stat_value.setText("—")
        self.task_value.setText(task)
        self.camera_value.setText("—")
        self.dataset_value.setText("—")
        self.path_value.setText(path)
        self.run_button.setText(button)
        self.run_button.setEnabled(False)
        self._set_ready_badge("等待选择", ready=False)

    def _render_selection(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None = None,
    ) -> None:
        if current is None:
            self._show_empty_selection()
            return
        workflow_id = self._workflow_id()
        if workflow_id == "inference":
            self._render_inference_selection(current)
            return
        if workflow_id == "post_training":
            self._render_post_training_selection(current)
            return
        project_id = self._project_id()
        type_id = self._selected_type_id()
        if not project_id or not type_id:
            self._show_empty_selection()
            return

        from .collection_adapter import collection_preview

        try:
            preview = collection_preview(self.registry, project_id, type_id)
        except (PlatformError, OSError, ValueError) as exc:
            self._show_empty_selection()
            self.content_title.setText("当前类别无法使用")
            self.content_subtitle.setText(str(exc))
            self.run_button.setText("配置不可用")
            self.status_label.setText(f"{project_id}/{type_id} 配置读取失败。")
            return

        self.current_preview = preview
        selected = preview["selected_collection_type"]
        collection = preview["collection"]
        camera_contract = preview["camera_contract"]
        storage = preview["storage"]
        display_name = str(selected["display_name"])
        hint = CATEGORY_HINTS.get(type_id, "独立分类采集")

        self.content_title.setText(display_name)
        self.content_subtitle.setText(hint)
        roles = camera_contract["capture_camera_roles"]
        self.camera_stat_value.setText(f"{len(roles)} 路")
        self.size_stat_value.setText(
            f"{collection['camera_width']}×{collection['camera_height']}"
        )
        self.fps_stat_value.setText(f"{collection['fps']} FPS")
        self.episode_stat_value.setText(f"{collection['num_episodes']} 条")
        self.task_value.setText(TASK_TEXTS.get(type_id, str(preview["task_prompt"])))
        self.camera_value.setText(
            "  ·  ".join(CAMERA_NAMES.get(role, role) for role in roles)
        )
        self.dataset_value.setText(str(preview["dataset_name"]))
        self.path_value.setText(str(storage["normal"]))

        blockers = preview["launch_blockers"]
        if preview["launch_ready"]:
            self.run_button.setText(f"开始采集 · {display_name}")
            self.run_button.setEnabled(True)
            self._set_ready_badge("可以开始", ready=True)
            self.status_label.setText(
                f"已选择 {project_id}/{type_id}，数据将自动保存到该类别目录。"
            )
        else:
            self.run_button.setText("配置不可用")
            self.run_button.setEnabled(False)
            self._set_ready_badge("需要检查", ready=False)
            self.status_label.setText(
                f"{project_id}/{type_id} 有 {len(blockers)} 项配置问题。"
            )

    def _render_inference_selection(self, current: QListWidgetItem) -> None:
        from .workflow_plans import inference_preview

        project_id = self._project_id()
        task_type_id = current.data(Qt.UserRole)
        strategy = self.inference_panel.merge_strategy()
        asset = (
            self._sync_inference_checkpoint_variants(task_type_id)
            if isinstance(task_type_id, str)
            else None
        )
        if not project_id or asset is None or strategy not in {"legacy", "rtc"}:
            self._show_empty_selection()
            return
        previous_selection = self.inference_panel.session.selection
        try:
            preview = inference_preview(self.registry, project_id, asset, strategy)
            self.inference_panel.set_selection(project_id, asset, preview)
        except (PlatformError, OSError, ValueError) as exc:
            if self.inference_panel.session.has_resources and previous_selection is not None:
                self._restore_inference_asset_selection(
                    previous_selection.asset_identity
                )
                self.inference_panel.strategy_box.blockSignals(True)
                strategy_index = self.inference_panel.strategy_box.findData(
                    previous_selection.merge_strategy
                )
                if strategy_index >= 0:
                    self.inference_panel.strategy_box.setCurrentIndex(strategy_index)
                self.inference_panel.strategy_box.blockSignals(False)
                self.status_label.setText(
                    "当前推理资源仍归原 checkpoint/runtime 所有；请先卸载再切换。"
                )
            else:
                self._show_empty_selection()
            self.inference_panel.record_error(str(exc))
            return
        self.current_preview = preview
        self.content_title.setText(asset.display_name)
        model_load_ready = bool(preview.get("model_load_ready"))
        if strategy == "rtc":
            subtitle = "RTC 固定 H=50、d 初值 5；当前仍只开放离线协议检查。"
        elif model_load_ready:
            subtitle = (
                "Legacy 可完整校验并加载模型服务；"
                "恢复起始位与真机 Rollout 仍保持锁定。"
            )
        else:
            subtitle = "保留原始非 RTC 行为，用作后续回归基线。"
        self.content_subtitle.setText(subtitle)
        contract = asset.raw.get("contract", {})
        cameras = contract.get("camera_roles", ["head", "left_wrist", "right_wrist"])
        self.camera_stat_value.setText(f"{len(cameras)} 路")
        self.size_stat_value.setText(asset.model_family)
        self.fps_stat_value.setText(f"{contract.get('control_hz', 30)} Hz")
        self.episode_stat_value.setText(f"step {asset.global_step}")
        self.task_value.setText(asset.task_prompt)
        self.camera_value.setText("  ·  ".join(CAMERA_NAMES.get(role, role) for role in cameras))
        self.dataset_value.setText(asset.identity)
        self.path_value.setText(str(asset.manifest_path.parent))
        self.run_button.setText(
            "创建 RTC 离线 Mock 清单" if strategy == "rtc" else "创建 Legacy Mock 清单"
        )
        self.run_button.setEnabled(bool(preview["mock_ready"]))
        badge_text = (
            "模型可加载"
            if model_load_ready
            else ("Mock 可用" if preview["mock_ready"] else "需要检查")
        )
        self._set_ready_badge(
            badge_text,
            ready=bool(model_load_ready or preview["mock_ready"]),
        )
        self.status_label.setText(
            "模型服务可离线加载；相机、CAN 与机器人依然不会被访问。"
            if model_load_ready
            else "真实推理仍锁定；本操作不会访问相机、CAN 或机器人。"
        )

    def _render_post_training_selection(self, current: QListWidgetItem) -> None:
        from .workflow_plans import post_training_preview

        project_id = self._project_id()
        method_id = current.data(Qt.UserRole)
        identity = self.variant_box.currentData()
        method = self.method_by_id.get(method_id)
        asset = self.asset_by_identity.get(identity)
        if not project_id or method is None or asset is None:
            self._show_empty_selection()
            return
        try:
            preview = post_training_preview(self.registry, project_id, method, asset)
        except (PlatformError, OSError, ValueError) as exc:
            self._show_empty_selection()
            self.content_subtitle.setText(str(exc))
            return
        self.current_preview = preview
        self.content_title.setText(str(method.raw["display_name"]))
        self.content_subtitle.setText(str(method.raw.get("description", "")))
        self.camera_stat_value.setText("离线" if method.raw["hardware_access"] == "none" else "闭环")
        self.size_stat_value.setText(str(method.raw.get("execution_environment", "—")))
        self.fps_stat_value.setText("未启动")
        self.episode_stat_value.setText(f"{len(preview['dataset_releases'])} release")
        self.task_value.setText(f"起始模型：{asset.display_name}")
        self.camera_value.setText("训练适配器尚未启动")
        self.dataset_value.setText(
            "、".join(preview["dataset_releases"]) or "尚无不可变 dataset release"
        )
        self.path_value.setText(str(self.registry.paths.run_root(project_id) / "post_train"))
        self.run_button.setText("创建后训练计划（不启动）")
        self.run_button.setEnabled(True)
        self._set_ready_badge("可规划", ready=True)
        self.status_label.setText(
            "计划会记录 checkpoint、方法和阻塞项，不会启动 GPU/机器人任务。"
        )

    def _set_ready_badge(self, text: str, *, ready: bool) -> None:
        self.ready_badge.setText(text)
        self.ready_badge.setProperty("ready", ready)
        self.ready_badge.style().unpolish(self.ready_badge)
        self.ready_badge.style().polish(self.ready_badge)

    def _validate(self) -> None:
        try:
            count = self.registry.validate_all_profiles()
            projects = self.registry.list_projects(include_disabled=True)
        except (PlatformError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "项目检查失败", str(exc))
            return
        QMessageBox.information(
            self,
            "项目检查通过",
            f"已检查 {len(projects)} 个项目和 {count} 份共享配置。",
        )

    def _launch_selected(self) -> None:
        if self.active_workflow:
            return
        workflow_id = self._workflow_id()
        if workflow_id == "inference":
            self._prepare_inference_mock_selected()
            return
        if workflow_id == "post_training":
            self._prepare_post_training_selected()
            return
        project_id = self._project_id()
        type_id = self._selected_type_id()
        if not project_id or not type_id:
            QMessageBox.critical(self, "无法开始采集", "请先选择一种数据类别。")
            return

        from .collection_adapter import collection_preview

        try:
            preview = collection_preview(self.registry, project_id, type_id)
        except (PlatformError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "无法开始采集", str(exc))
            return
        if not preview["launch_ready"]:
            QMessageBox.critical(
                self,
                "启动检查未通过",
                "请检查以下配置：\n- " + "\n- ".join(preview["launch_blockers"]),
            )
            return

        selected = preview["selected_collection_type"]
        cameras = preview["camera_contract"]["capture_camera_roles"]
        camera_names = "、".join(CAMERA_NAMES.get(role, role) for role in cameras)
        answer = QMessageBox.question(
            self,
            "确认开始采集",
            f"项目：{project_id}\n"
            f"数据类别：{selected['display_name']}\n"
            f"本次任务：{preview['task_prompt']}\n"
            f"采集相机：{camera_names}\n"
            f"保存位置：{preview['storage']['normal']}\n\n"
            "接下来会先检查相机和 CAN，然后打开原来的数采页面。"
            "是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self.active_workflow = True
        self.project_box.setEnabled(False)
        self.workflow_box.setEnabled(False)
        self.category_list.setEnabled(False)
        self.validate_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self._set_ready_badge("正在采集", ready=True)
        self.status_label.setText(f"正在启动 {project_id}/{type_id} 数采页面……")

        def worker() -> None:
            error: BaseException | None = None
            return_code = 1
            try:
                from .collection_adapter import launch_collection

                return_code = launch_collection(
                    self.registry,
                    project_id,
                    type_id,
                    confirmation=f"{project_id}/{type_id}",
                    confirmation_token=preview["launch_confirmation_token"],
                )
            except BaseException as exc:
                error = exc
            self.workflow_results.put((project_id, type_id, return_code, error))

        threading.Thread(
            target=worker,
            name="collection-launch",
            daemon=False,
        ).start()
        self.poll_timer.start()

    def _dispatch_inference_action(self, action: str) -> None:
        """Route reviewed inference actions without blocking Qt's main thread."""

        if action == "load":
            self._begin_inference_load()
            return
        if action == "unload":
            self._begin_inference_unload()
            return
        if action == "restore":
            self._begin_inference_restore()
            return
        if action == "start":
            self._begin_inference_start()
            return
        if action == "stop":
            self._begin_inference_stop()
            return
        self._show_inference_action_blocker(action)

    def _revalidate_inference_action(self) -> dict[str, Any]:
        """Resolve the visible asset/strategy again immediately before an action."""

        from .workflow_plans import inference_preview

        project_id = self._project_id()
        strategy = self.inference_panel.merge_strategy()
        asset = self._selected_inference_asset()
        if not project_id or asset is None or strategy not in {"legacy", "rtc"}:
            raise PlatformError("请先选择 checkpoint 和推理策略")
        preview = inference_preview(self.registry, project_id, asset, strategy)
        self.inference_panel.set_selection(project_id, asset, preview)
        self.current_preview = preview
        return preview

    def _create_inference_runtime_adapter(self) -> Any:
        factory = self._inference_adapter_factory
        if factory is not None:
            return factory(self.registry, self._enqueue_inference_log)
        from .inference_runtime import LogisticsPi05RuntimeAdapter

        return LogisticsPi05RuntimeAdapter(
            self.registry,
            log_callback=self._enqueue_inference_log,
        )

    def _enqueue_inference_log(self, message: str) -> None:
        """Accept adapter logs from any thread without touching Qt widgets."""

        self.inference_log_messages.put(str(message))

    def _drain_inference_logs(self) -> None:
        """Render queued adapter logs; this method is called only by Qt."""

        while True:
            try:
                message = self.inference_log_messages.get_nowait()
            except queue.Empty:
                return
            self.inference_panel.append_log(message)

    def _ensure_inference_runtime_adapter(
        self, preview: dict[str, Any]
    ) -> Any:
        adapter = self.inference_panel.runtime_adapter
        if adapter is not None:
            if self.inference_panel._adapter_matches_preview(adapter, preview):
                return adapter
            if self.inference_panel.session.has_resources:
                raise PlatformError(
                    "已加载模型的 runtime 指纹与当前选择不一致；"
                    "请先卸载"
                )
            self.inference_panel.release_runtime_adapter(adapter)
        adapter = self._create_inference_runtime_adapter()
        self._drain_inference_logs()
        try:
            self.inference_panel.register_runtime_adapter(adapter)
        except BaseException:
            # Construction never starts a process.  If a custom adapter does,
            # its exact owner is still asked to clean itself before we forget it.
            try:
                adapter.shutdown()
            except BaseException:
                pass
            raise
        return adapter

    def _begin_inference_load(self) -> None:
        if self.inference_worker_active:
            self.inference_panel.append_log("模型服务操作正在进行，已忽略重复请求。")
            return
        try:
            preview = self._revalidate_inference_action()
            session = self.inference_panel.session
            if (
                session.loaded_selection is not None
                and session.loaded_selection != session.selection
            ):
                raise PlatformError(
                    "请先卸载已加载的 checkpoint，再加载当前选择"
                )
            if not session.buttons.load_enabled:
                self._show_inference_action_blocker("load")
                return
            adapter = self._ensure_inference_runtime_adapter(preview)
            selection = session.selection
            if selection is None:
                raise PlatformError("加载前的精确推理选择丢失")
            disposition = session.begin_load(
                str(preview["selection_contract_sha256"])
            )
            if getattr(disposition, "value", disposition) == "reused":
                self.inference_panel.record_runtime_status(
                    "当前 checkpoint 的模型服务已就绪，无需重复加载。",
                    severity="ready",
                )
                return
        except (PlatformError, OSError, ValueError, KeyError) as exc:
            self._drain_inference_logs()
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法加载模型服务", str(exc))
            return

        self.inference_panel.refresh_session_state()
        self.inference_panel.record_runtime_status(
            "正在完整校验 model、norm_stats 与 metadata，然后启动 loopback 模型服务……"
        )
        try:
            self._start_inference_worker("load", selection, adapter)
        except BaseException as exc:
            cleanup_known_safe = False
            try:
                adapter.shutdown()
                cleanup_known_safe = True
            except BaseException:
                pass
            session.fail_operation(
                f"cannot start model-load worker: {exc}",
                server_state_known_safe=cleanup_known_safe,
            )
            if cleanup_known_safe:
                self.inference_panel.release_runtime_adapter(adapter)
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法启动模型加载任务", str(exc))

    def _begin_inference_unload(self) -> None:
        if self.inference_worker_active:
            self.inference_panel.append_log("模型服务操作正在进行，已忽略重复请求。")
            return
        # Re-resolution is mandatory for auditability.  Cleanup remains
        # available even if tracked configuration drifted after load.
        try:
            self._revalidate_inference_action()
        except (PlatformError, OSError, ValueError) as exc:
            self.inference_panel.append_log(
                f"卸载前重解析失败（仍使用已记录的资源 owner 执行清理）：{exc}"
            )
        session = self.inference_panel.session
        adapter = self.inference_panel.runtime_adapter
        if adapter is None or not session.buttons.unload_enabled:
            self._show_inference_action_blocker("unload")
            return
        try:
            session.begin_unload()
        except PlatformError as exc:
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法卸载模型服务", str(exc))
            return
        selection = session.loaded_selection
        self.inference_panel.refresh_session_state()
        self.inference_panel.record_runtime_status("正在关闭当前模型服务……")
        try:
            self._start_inference_worker("unload", selection, adapter)
        except BaseException as exc:
            # No worker code ran, so the already-loaded server remains the
            # known owner and stays available for another cleanup attempt.
            session.fail_operation(
                f"cannot start model-unload worker: {exc}",
                server_state_known_safe=True,
            )
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法启动模型卸载任务", str(exc))

    def _begin_inference_restore(self) -> None:
        if self.inference_worker_active:
            self.inference_panel.append_log("推理操作正在进行，已忽略重复恢复请求。")
            return
        try:
            preview = self._revalidate_inference_action()
            session = self.inference_panel.session
            adapter = self.inference_panel.runtime_adapter
            if adapter is None or not session.buttons.restore_enabled:
                self._show_inference_action_blocker("restore")
                return
            selection = session.selection
            if selection is None:
                raise PlatformError("恢复起始位前的精确推理选择丢失")
            session.begin_restore(str(preview["selection_contract_sha256"]))
        except (PlatformError, OSError, ValueError, KeyError) as exc:
            self._drain_inference_logs()
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法恢复起始位", str(exc))
            return

        self.inference_panel.refresh_session_state()
        self.inference_panel.record_runtime_status(
            "正在使用重新校验后的精确选择恢复真机起始位……"
        )
        try:
            self._start_inference_worker("restore", selection, adapter)
        except BaseException as exc:
            # The worker never ran, so neither the client nor robot could have
            # changed as part of this request.
            session.fail_operation(
                f"cannot start restore worker: {exc}",
                server_state_known_safe=True,
                robot_state_known_safe=True,
            )
            self.inference_panel.record_error(str(exc))
            self.inference_panel.refresh_session_state()
            QMessageBox.critical(self, "无法启动起始位恢复任务", str(exc))

    def _begin_inference_start(self) -> None:
        if self.inference_worker_active:
            self.inference_panel.append_log("推理操作正在进行，已忽略重复启动请求。")
            return
        try:
            preview = self._revalidate_inference_action()
            session = self.inference_panel.session
            adapter = self.inference_panel.runtime_adapter
            if adapter is None or not session.buttons.start_enabled:
                self._show_inference_action_blocker("start")
                return
            selection = session.selection
            if selection is None:
                raise PlatformError("启动 Rollout 前的精确推理选择丢失")
        except (PlatformError, OSError, ValueError, KeyError) as exc:
            self._drain_inference_logs()
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法开始 Rollout", str(exc))
            return

        # The operator's explicit Start click is the confirmation. Keep exact
        # revalidation, restored-pose state, locks and duplicate-start guards.
        try:
            session.begin_start(str(preview["selection_contract_sha256"]))
        except (PlatformError, ValueError, KeyError) as exc:
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法开始 Rollout", str(exc))
            return

        self.inference_panel.refresh_session_state()
        self.inference_panel.record_runtime_status(
            "已点击开始 Rollout；正在启动 Rollout client……"
        )
        try:
            self._start_inference_worker("start", selection, adapter)
        except BaseException as exc:
            session.fail_operation(
                f"cannot start rollout worker: {exc}",
                server_state_known_safe=True,
                client_confirmed_stopped=True,
                robot_state_known_safe=True,
            )
            self.inference_panel.record_error(str(exc))
            self.inference_panel.refresh_session_state()
            QMessageBox.critical(self, "无法启动 Rollout 任务", str(exc))

    def _begin_inference_stop(self) -> None:
        """Stop the current client through its owner even if config drifted."""

        if self.inference_worker_active:
            self.inference_panel.append_log("推理操作正在进行，已忽略重复停止请求。")
            return
        session = self.inference_panel.session
        adapter = self.inference_panel.runtime_adapter
        # Stop intentionally does not re-resolve the visible selection.  The
        # live resource owner must remain recoverable after tracked config or
        # UI selection drift.
        if adapter is None or not session.buttons.stop_enabled:
            self._show_inference_action_blocker("stop")
            return
        selection = session.loaded_selection
        try:
            session.begin_stop()
        except PlatformError as exc:
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "无法停止 Rollout", str(exc))
            return
        self.inference_panel.refresh_session_state()
        self.inference_panel.record_runtime_status(
            "正在停止 Rollout client；模型服务将保持加载以便继续复用……"
        )
        try:
            self._start_inference_worker("stop", selection, adapter)
        except BaseException as exc:
            # A running client could not be stopped, so latch the uncertainty
            # and preserve the same adapter as the only cleanup owner.
            session.fail_operation(
                f"cannot start rollout-stop worker: {exc}",
                server_state_known_safe=True,
            )
            self.inference_panel.record_error(str(exc))
            self.inference_panel.refresh_session_state()
            QMessageBox.critical(self, "无法启动 Rollout 停止任务", str(exc))

    def _start_inference_worker(
        self,
        action: str,
        selection: Any,
        adapter: Any,
        *,
        review_accepted: bool | None = None,
    ) -> None:
        """Run all potentially slow runtime I/O away from Qt's thread."""

        if self.inference_worker_active:
            raise RuntimeError("an inference worker is already active")

        def worker() -> None:
            result: Any = None
            error: BaseException | None = None
            cleanup_known_safe = False
            try:
                if action == "load":
                    # load() owns the immediate-before-Popen full hash gate;
                    # calling validate_checkpoint() here would read 7.47 GB twice.
                    adapter.load(selection)
                    adapter.transport_preflight(selection)
                elif action == "unload":
                    adapter.unload()
                elif action == "restore":
                    adapter.restore_start_pose(selection)
                elif action == "start":
                    adapter.start_rollout(selection)
                elif action == "stop":
                    adapter.stop_rollout()
                elif action == "finalize":
                    adapter.finalize_rollout()
                elif action == "review":
                    requested_acceptance = review_accepted is True
                    result = (
                        requested_acceptance,
                        bool(
                            adapter.review_rollout(
                                accepted=requested_acceptance
                            )
                        ),
                    )
                elif action == "commit":
                    adapter.commit_rollout()
                elif action == "shutdown":
                    adapter.shutdown()
                else:
                    raise RuntimeError(f"unsupported inference worker action: {action}")
            except BaseException as exc:
                error = exc
                if action in {"load", "unload"}:
                    try:
                        adapter.shutdown()
                        cleanup_known_safe = True
                    except BaseException as cleanup_exc:
                        error = RuntimeError(
                            f"{exc}; runtime cleanup also failed: {cleanup_exc}"
                        )
            self.inference_results.put(
                (
                    action,
                    selection,
                    adapter,
                    result,
                    error,
                    cleanup_known_safe,
                )
            )

        self.inference_worker_active = True
        self.inference_worker = threading.Thread(
            target=worker,
            name=f"inference-{action}",
            daemon=False,
        )
        try:
            self.inference_worker.start()
        except BaseException:
            self.inference_worker_active = False
            self.inference_worker = None
            raise
        self.inference_poll_timer.start()

    def _poll_inference_result(self) -> None:
        self._drain_inference_logs()
        try:
            action, selection, adapter, worker_result, error, cleanup_known_safe = (
                self.inference_results.get_nowait()
            )
        except queue.Empty:
            return
        self.inference_poll_timer.stop()
        self.inference_worker_active = False
        self.inference_worker = None
        session = self.inference_panel.session

        def start_followup(
            followup_action: str,
            *,
            review_accepted: bool | None = None,
        ) -> None:
            try:
                self._start_inference_worker(
                    followup_action,
                    selection,
                    adapter,
                    review_accepted=review_accepted,
                )
            except BaseException as exc:
                if session.operation.value != "idle":
                    session.fail_operation(
                        f"cannot start {followup_action} worker: {exc}",
                        server_state_known_safe=True,
                    )
                raise PlatformError(
                    f"无法启动 {followup_action} 后续任务：{exc}"
                ) from exc

        try:
            if action == "load":
                if error is None:
                    if selection != session.selection:
                        raise PlatformError(
                            "加载完成时选择 token 已变化，runtime 状态已锁定为未知"
                        )
                    session.finish_load()
                    self.inference_panel.record_runtime_status(
                        "模型服务已就绪，合成输入预检通过；"
                        "未访问相机、CAN 或机器人。",
                        severity="ready",
                    )
                else:
                    session.fail_operation(
                        f"model load failed: {error}",
                        server_state_known_safe=cleanup_known_safe,
                    )
                    if cleanup_known_safe:
                        self.inference_panel.release_runtime_adapter(adapter)
                    self.inference_panel.record_error(str(error))
            elif action == "unload":
                if error is None or cleanup_known_safe:
                    session.finish_unload()
                    self.inference_panel.release_runtime_adapter(adapter)
                    message = "模型服务已卸载，可以选择其他 checkpoint。"
                    if error is not None:
                        message = (
                            "unload 返回异常，但 shutdown 已确认模型服务"
                            f"安全退出：{error}"
                        )
                    self.inference_panel.record_runtime_status(
                        message,
                        severity="ready",
                    )
                else:
                    session.fail_operation(
                        f"model unload failed: {error}",
                        server_state_known_safe=False,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "restore":
                if error is None:
                    if selection != session.selection:
                        raise PlatformError(
                            "恢复完成时选择 token 已变化，机器人状态已锁定为未知"
                        )
                    session.finish_restore()
                    self.inference_panel.record_runtime_status(
                        "起始位恢复完成；当前精确选择可以启动 Rollout。",
                        severity="ready",
                    )
                else:
                    session.fail_operation(
                        f"start-pose restore failed: {error}",
                        server_state_known_safe=False,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "start":
                if error is None:
                    if selection != session.selection:
                        raise PlatformError(
                            "Rollout 启动完成时选择 token 已变化，client 状态已锁定为未知"
                        )
                    session.finish_start()
                    self.inference_panel.record_runtime_status(
                        "Rollout 正在运行；Stop 始终由当前 runtime owner 执行。",
                        severity="ready",
                    )
                else:
                    session.fail_operation(
                        f"rollout start failed: {error}",
                        server_state_known_safe=False,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "stop":
                if error is None:
                    session.finish_stop(finalize_capture=True)
                    self.inference_panel.record_runtime_status(
                        "Rollout client 已停止；正在离线整理本轮 capture 到 staging……"
                    )
                    start_followup("finalize")
                else:
                    session.fail_operation(
                        f"rollout stop failed: {error}",
                        server_state_known_safe=False,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "finalize":
                if error is None:
                    session.finish_finalize(review_required=True)
                    answer = QMessageBox.question(
                        self,
                        "保留本轮 Rollout？",
                        "本轮 capture 已完成 staging。是否进入审核并保留本轮数据？\n\n"
                        "选择“否”会将本轮保留在隔离 staging，不会提交到项目数据分区。",
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    requested_acceptance = answer == QMessageBox.Yes
                    self.inference_panel.record_runtime_status(
                        "正在记录人工保留决定并复核 staging……"
                    )
                    start_followup(
                        "review",
                        review_accepted=requested_acceptance,
                    )
                else:
                    session.fail_operation(
                        f"rollout finalize failed: {error}",
                        server_state_known_safe=True,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "review":
                if error is None:
                    if (
                        not isinstance(worker_result, tuple)
                        or len(worker_result) != 2
                    ):
                        raise PlatformError("rollout review 返回了无效结果")
                    requested_acceptance, review_approved = worker_result
                    commit_requested = bool(
                        requested_acceptance and review_approved
                    )
                    session.finish_review(commit_requested=commit_requested)
                    if commit_requested:
                        self.inference_panel.record_runtime_status(
                            "人工审核已接受；正在提交到当前项目的 rollout 分区……"
                        )
                        start_followup("commit")
                    else:
                        self.inference_panel.record_runtime_status(
                            "本轮未提交；capture/staging 已留在隔离区，可离线复核。",
                            severity="ready",
                        )
                else:
                    session.fail_operation(
                        f"rollout review failed: {error}",
                        server_state_known_safe=True,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "commit":
                if error is None:
                    session.finish_commit()
                    self.inference_panel.record_runtime_status(
                        "本轮审核数据已提交；模型服务保持加载，可恢复起始位后继续。",
                        severity="ready",
                    )
                else:
                    session.fail_operation(
                        f"rollout commit failed: {error}",
                        server_state_known_safe=True,
                    )
                    self.inference_panel.record_error(str(error))
            elif action == "shutdown":
                if error is None:
                    session.finish_shutdown()
                    self.inference_panel.release_runtime_adapter(adapter)
                    self.inference_panel.record_runtime_status(
                        "模型服务已 shutdown，资源状态确认为已释放。",
                        severity="ready",
                    )
                else:
                    session.fail_operation(
                        f"runtime shutdown failed: {error}",
                        server_state_known_safe=False,
                    )
                    self.inference_panel.record_error(str(error))
            else:
                raise PlatformError(f"unknown inference worker result: {action}")
        except (PlatformError, RuntimeError, ValueError) as transition_exc:
            if session.operation.value != "idle":
                session.fail_operation(
                    f"runtime state transition failed: {transition_exc}",
                    server_state_known_safe=False,
                )
            self.inference_panel.record_error(str(transition_exc))
            error = transition_exc

        self.inference_panel.refresh_session_state()
        self._apply_inference_interlocks()
        if error is not None and not (
            action == "unload" and cleanup_known_safe
        ):
            QMessageBox.critical(
                self,
                "推理操作失败",
                str(error),
            )

        if action == "shutdown" and error is None:
            should_close = self._close_after_inference_shutdown
            self._close_after_inference_shutdown = False
            if should_close:
                QTimer.singleShot(0, self.close)
        elif action == "shutdown":
            self._close_after_inference_shutdown = False

    def _begin_inference_shutdown_for_close(self) -> bool:
        adapter = self.inference_panel.runtime_adapter
        if adapter is None or self.inference_worker_active:
            return False
        try:
            self.inference_panel.session.begin_shutdown()
        except PlatformError as exc:
            self.inference_panel.record_error(str(exc))
            return False
        self._close_after_inference_shutdown = True
        self.inference_panel.refresh_session_state()
        self.inference_panel.record_runtime_status(
            "窗口将在模型服务安全 shutdown 后关闭……"
        )
        try:
            self._start_inference_worker(
                "shutdown",
                self.inference_panel.session.loaded_selection,
                adapter,
            )
        except BaseException as exc:
            self._close_after_inference_shutdown = False
            self.inference_panel.session.fail_operation(
                f"cannot start runtime-shutdown worker: {exc}",
                server_state_known_safe=False,
            )
            self.inference_panel.record_error(str(exc))
            self.inference_panel.refresh_session_state()
            return False
        return True

    def _show_inference_action_blocker(self, action: str) -> None:
        labels = {
            "load": "加载 / 切换权重",
            "unload": "卸载权重",
            "restore": "恢复到起始位置",
            "start": "开始 Rollout",
            "stop": "停止并评分",
            "takeover": "停止并人类接管",
            "finish_takeover": "接管结束",
        }
        capabilities = self.inference_panel.session.capabilities
        blockers = capabilities.blockers if capabilities is not None else ()
        if action == "load" and capabilities is not None:
            blockers = tuple(
                getattr(capabilities, "model_load_blockers", blockers)
            )
        details = "\n- ".join(blockers) if blockers else "真实运行适配器尚未注册。"
        message = (
            f"{labels.get(action, action)} 当前被安全门控锁定。\n\n"
            f"阻塞项：\n- {details}\n\n"
            "离线检查仍可使用；本操作没有访问任何硬件。"
        )
        self.inference_panel.append_log(
            f"已阻止真实动作：{labels.get(action, action)}"
        )
        QMessageBox.information(self, "真实推理尚未就绪", message)

    def _prepare_inference_mock_selected(self) -> None:
        from .workflow_plans import prepare_inference_mock

        project_id = self._project_id()
        asset = self._selected_inference_asset()
        strategy = self.inference_panel.merge_strategy()
        if not project_id or asset is None or strategy not in {"legacy", "rtc"}:
            QMessageBox.critical(self, "无法创建 Mock", "请先选择 checkpoint 和推理策略。")
            return
        try:
            path = prepare_inference_mock(
                self.registry,
                project_id,
                asset.model_id,
                asset.asset_id,
                merge_strategy=strategy,
            )
        except (PlatformError, OSError, ValueError) as exc:
            self.inference_panel.record_error(str(exc))
            QMessageBox.critical(self, "Mock 清单创建失败", str(exc))
            return
        self.inference_panel.record_offline_manifest(path)
        QMessageBox.information(
            self,
            "Mock 清单已创建",
            f"未访问任何硬件。\n\n{path}",
        )

    def _prepare_post_training_selected(self) -> None:
        from .workflow_plans import prepare_post_training_plan

        project_id = self._project_id()
        item = self.category_list.currentItem()
        method_id = item.data(Qt.UserRole) if item is not None else None
        identity = self.variant_box.currentData()
        asset = self.asset_by_identity.get(identity)
        if not project_id or not isinstance(method_id, str) or asset is None:
            QMessageBox.critical(self, "无法创建计划", "请先选择方法和起始 checkpoint。")
            return
        try:
            path = prepare_post_training_plan(
                self.registry,
                project_id,
                method_id,
                asset.model_id,
                asset.asset_id,
            )
        except (PlatformError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "后训练计划创建失败", str(exc))
            return
        QMessageBox.information(
            self,
            "后训练计划已创建",
            f"训练未启动；阻塞项已写入计划。\n\n{path}",
        )

    def _poll_workflow_result(self) -> None:
        try:
            project_id, type_id, return_code, error = self.workflow_results.get_nowait()
        except queue.Empty:
            return
        self.poll_timer.stop()
        self.active_workflow = False
        self.project_box.setEnabled(True)
        self.workflow_box.setEnabled(True)
        self.category_list.setEnabled(True)
        self.validate_button.setEnabled(True)
        self._render_selection(self.category_list.currentItem())
        if error is not None:
            QMessageBox.critical(self, "数采运行失败", str(error))
        elif return_code != 0:
            QMessageBox.critical(
                self,
                "数采页面已退出",
                f"数采页面的退出码为 {return_code}。",
            )
        else:
            QMessageBox.information(
                self,
                "本次采集已结束",
                f"{project_id}/{type_id} 的数采页面已正常关闭。",
            )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.active_workflow:
            QMessageBox.warning(
                self,
                "正在采集",
                "请先关闭数采页面并等待采集流程结束，再关闭本窗口。",
            )
            event.ignore()
            return
        if self.inference_worker_active:
            QMessageBox.information(
                self,
                "模型服务操作进行中",
                "请等待当前加载、卸载或 shutdown 完成。"
                "窗口保持打开，界面不会卡住。",
            )
            event.ignore()
            return
        if self.inference_panel.session.has_resources:
            answer = QMessageBox.question(
                self,
                "关闭推理控制台",
                "推理资源仍处于加载、运行或状态未知。关闭前必须停止 client、"
                "卸载 server 并释放资源锁。是否执行 shutdown？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            if not self._begin_inference_shutdown_for_close():
                QMessageBox.critical(
                    self,
                    "无法安全关闭",
                    "无法启动 runtime shutdown，窗口保持打开；"
                    "请检查日志并人工处理。",
                )
            event.ignore()
            return
        event.accept()


def launch_gui() -> None:
    if QApplication.instance() is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication(sys.argv)
    apply_app_theme(app)
    window = ControlCenter()
    window.show()
    app.exec_()
