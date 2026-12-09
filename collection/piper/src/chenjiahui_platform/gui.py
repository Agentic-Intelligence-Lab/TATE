from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, ttk

from .errors import PlatformError
from .paths import WorkspacePaths
from .registry import ProjectRegistry


class ControlCenter(ttk.Frame):
    """Unified project browser and reviewed workflow launcher."""

    COLORS = {
        "canvas": "#F3EFE7",
        "surface": "#FFFDF9",
        "surface_alt": "#F7F3EC",
        "ink": "#18344F",
        "text": "#24384E",
        "muted": "#6A7B8F",
        "border": "#D8D0C2",
        "accent": "#2D8F68",
        "accent_dark": "#237355",
        "accent_soft": "#E7F3ED",
        "warning": "#8A6416",
        "warning_soft": "#FFF4CC",
        "danger": "#8A2F21",
        "danger_soft": "#FFF3ED",
        "disabled": "#A9B1B8",
    }

    def __init__(self, master: tk.Tk):
        super().__init__(master, padding=18)
        self.master = master
        self.registry = ProjectRegistry(WorkspacePaths.discover())
        self.projects = self.registry.list_projects(include_disabled=True)
        self.project_by_id = {project.project_id: project for project in self.projects}
        self.project_var = tk.StringVar()
        self.mode_var = tk.StringVar()
        self.collection_type_var = tk.StringVar()
        self.collection_type_id_by_label: dict[str, str] = {}
        self.content_title_var = tk.StringVar(value="项目数据采集")
        self.status_var = tk.StringVar(value="尚未选择可运行的工作流。")
        self.collection_var = tk.StringVar(value="请选择一个数采项目。")
        self.safety_var = tk.StringVar(value="人工示教")
        self.active_workflow = False
        self.workflow_results: queue.Queue[
            tuple[str, str, int, BaseException | None]
        ] = queue.Queue()
        self.display_font = self._pick_font(
            ["nimbus sans l", "helvetica", "clearlyu", "song ti"],
            "TkDefaultFont",
        )
        self.body_font = self._pick_font(
            ["nimbus sans l", "helvetica", "clearlyu", "song ti"],
            "TkDefaultFont",
        )
        self.mono_font = self._pick_font(
            ["nimbus mono l", "courier 10 pitch", "courier", "fixed"],
            "TkFixedFont",
        )
        self._build()
        self._load_initial_project()
        self.master.protocol("WM_DELETE_WINDOW", self._on_close)

    def _pick_font(self, preferred: list[str], fallback: str) -> str:
        available = set(tkfont.families(self.master))
        for family in preferred:
            if family in available:
                return family
        return fallback

    def _configure_styles(self) -> None:
        colors = self.COLORS
        style = ttk.Style(self.master)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("App.TFrame", background=colors["canvas"])
        style.configure("Surface.TFrame", background=colors["surface"])
        style.configure("SurfaceAlt.TFrame", background=colors["surface_alt"])
        style.configure(
            "Title.TLabel",
            background=colors["canvas"],
            foreground=colors["ink"],
            font=(self.display_font, 28, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=colors["canvas"],
            foreground=colors["muted"],
            font=(self.body_font, 12),
        )
        style.configure(
            "Eyebrow.TLabel",
            background=colors["surface"],
            foreground=colors["accent"],
            font=(self.body_font, 9, "bold"),
        )
        style.configure(
            "Section.TLabel",
            background=colors["surface"],
            foreground=colors["ink"],
            font=(self.display_font, 17, "bold"),
        )
        style.configure(
            "Field.TLabel",
            background=colors["surface"],
            foreground=colors["text"],
            font=(self.body_font, 10, "bold"),
        )
        style.configure(
            "Muted.TLabel",
            background=colors["surface"],
            foreground=colors["muted"],
            font=(self.body_font, 10),
        )
        style.configure(
            "Status.TLabel",
            background=colors["surface_alt"],
            foreground=colors["text"],
            font=(self.body_font, 10),
        )
        style.configure(
            "Safe.Badge.TLabel",
            background=colors["accent_soft"],
            foreground=colors["accent_dark"],
            font=(self.body_font, 9, "bold"),
            padding=(12, 7),
        )
        style.configure(
            "Locked.Badge.TLabel",
            background=colors["warning_soft"],
            foreground=colors["warning"],
            font=(self.body_font, 9, "bold"),
            padding=(12, 7),
        )
        style.configure(
            "App.TCombobox",
            fieldbackground=colors["surface_alt"],
            background=colors["surface_alt"],
            foreground=colors["ink"],
            arrowcolor=colors["accent"],
            bordercolor=colors["border"],
            lightcolor=colors["border"],
            darkcolor=colors["border"],
            padding=(11, 9),
            font=(self.body_font, 11),
        )
        style.map(
            "App.TCombobox",
            fieldbackground=[("readonly", colors["surface_alt"])],
            selectbackground=[("readonly", colors["surface_alt"])],
            selectforeground=[("readonly", colors["ink"])],
            bordercolor=[("focus", colors["accent"])],
        )
        style.configure(
            "Primary.TButton",
            background=colors["accent"],
            foreground="#FFFFFF",
            borderwidth=0,
            focusthickness=0,
            padding=(18, 11),
            font=(self.body_font, 10, "bold"),
        )
        style.map(
            "Primary.TButton",
            background=[
                ("active", colors["accent_dark"]),
                ("disabled", "#DCE0DD"),
            ],
            foreground=[("disabled", "#59645F")],
        )
        style.configure(
            "Secondary.TButton",
            background=colors["surface_alt"],
            foreground=colors["ink"],
            bordercolor=colors["border"],
            lightcolor=colors["border"],
            darkcolor=colors["border"],
            padding=(16, 10),
            font=(self.body_font, 10, "bold"),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#ECE6DC")],
            bordercolor=[("focus", colors["accent"])],
        )
        style.configure(
            "App.TNotebook",
            background=colors["surface"],
            borderwidth=0,
            tabmargins=(0, 0, 0, 12),
        )
        style.configure(
            "App.TNotebook.Tab",
            background=colors["surface"],
            foreground=colors["muted"],
            padding=(15, 10),
            borderwidth=0,
            font=(self.body_font, 10, "bold"),
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", colors["accent_soft"])],
            foreground=[("selected", colors["accent_dark"]), ("active", colors["ink"])],
        )

        self.master.option_add("*TCombobox*Listbox.font", (self.body_font, 11))
        self.master.option_add("*TCombobox*Listbox.background", colors["surface"])
        self.master.option_add("*TCombobox*Listbox.foreground", colors["ink"])
        self.master.option_add("*TCombobox*Listbox.selectBackground", colors["accent"])
        self.master.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")

    def _build(self) -> None:
        colors = self.COLORS
        self._configure_styles()
        self.configure(style="App.TFrame")
        self.grid(sticky="nsew")
        self.master.title("Chenjiahui Robotics · Unified Control Center")
        self.master.geometry("1220x820")
        self.master.minsize(1040, 700)
        self.master.configure(bg=colors["canvas"])
        self.master.columnconfigure(0, weight=1)
        self.master.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        self.configure(padding=(28, 24, 28, 22))

        header = ttk.Frame(self, style="App.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 22))
        header.columnconfigure(0, weight=1)
        title_stack = ttk.Frame(header, style="App.TFrame")
        title_stack.grid(row=0, column=0, sticky="w")
        ttk.Label(
            title_stack,
            text="Chenjiahui Robotics",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            title_stack,
            text="统一机器人项目与数据采集控制中心",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(3, 0))
        header_badge = tk.Label(
            header,
            text="PIPER  ·  DATA COLLECTION",
            bg=colors["ink"],
            fg="#FFF8D6",
            font=(self.body_font, 9, "bold"),
            padx=15,
            pady=9,
        )
        header_badge.grid(row=0, column=1, sticky="e")

        sidebar = tk.Frame(
            self,
            bg=colors["surface"],
            highlightbackground=colors["border"],
            highlightthickness=1,
            padx=22,
            pady=22,
        )
        sidebar.grid(row=1, column=0, sticky="nsew", padx=(0, 18))
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(8, weight=1)
        ttk.Label(sidebar, text="WORKSPACE", style="Eyebrow.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(sidebar, text="工作区", style="Section.TLabel").grid(
            row=1, column=0, sticky="w", pady=(4, 20)
        )

        ttk.Label(sidebar, text="项目", style="Field.TLabel").grid(
            row=2, column=0, sticky="w", pady=(0, 7)
        )
        self.project_box = ttk.Combobox(
            sidebar,
            textvariable=self.project_var,
            values=tuple(project.project_id for project in self.projects),
            state="readonly",
            style="App.TCombobox",
        )
        self.project_box.grid(row=3, column=0, sticky="ew")
        self.project_box.bind("<<ComboboxSelected>>", self._on_project_selected)

        ttk.Label(sidebar, text="运行模式", style="Field.TLabel").grid(
            row=4, column=0, sticky="w", pady=(18, 7)
        )
        self.mode_box = ttk.Combobox(
            sidebar,
            textvariable=self.mode_var,
            state="readonly",
            style="App.TCombobox",
        )
        self.mode_box.grid(row=5, column=0, sticky="ew")
        self.mode_box.bind("<<ComboboxSelected>>", self._on_mode_selected)

        ttk.Separator(sidebar).grid(row=6, column=0, sticky="ew", pady=22)
        safety_card = tk.Frame(
            sidebar,
            bg=colors["surface_alt"],
            padx=15,
            pady=14,
            highlightbackground="#E6DFD4",
            highlightthickness=1,
        )
        safety_card.grid(row=7, column=0, sticky="ew")
        tk.Label(
            safety_card,
            text="采集方式",
            bg=colors["surface_alt"],
            fg=colors["muted"],
            font=(self.body_font, 9, "bold"),
        ).pack(anchor="w")
        self.safety_badge = ttk.Label(
            safety_card,
            textvariable=self.safety_var,
            style="Locked.Badge.TLabel",
        )
        self.safety_badge.pack(anchor="w", pady=(8, 6))
        tk.Label(
            safety_card,
            text="选择采集类型后可直接打开共享数采 GUI，数据自动写入对应目录。",
            bg=colors["surface_alt"],
            fg=colors["muted"],
            justify="left",
            wraplength=245,
            font=(self.body_font, 9),
        ).pack(anchor="w")

        ttk.Button(
            sidebar,
            text="校验当前配置",
            command=self._validate,
            style="Secondary.TButton",
        ).grid(row=9, column=0, sticky="ew", pady=(18, 0))

        content_card = tk.Frame(
            self,
            bg=colors["surface"],
            highlightbackground=colors["border"],
            highlightthickness=1,
            padx=24,
            pady=20,
        )
        content_card.grid(row=1, column=1, sticky="nsew")
        content_card.grid_columnconfigure(0, weight=1)
        content_card.grid_rowconfigure(1, weight=1)

        content_header = ttk.Frame(content_card, style="Surface.TFrame")
        content_header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        content_header.columnconfigure(0, weight=1)
        heading_stack = ttk.Frame(content_header, style="Surface.TFrame")
        heading_stack.grid(row=0, column=0, sticky="w")
        ttk.Label(heading_stack, text="HUMAN COLLECTION", style="Eyebrow.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            heading_stack,
            textvariable=self.content_title_var,
            style="Section.TLabel",
        ).pack(
            anchor="w", pady=(3, 0)
        )
        self.run_button = ttk.Button(
            content_header,
            text="工作流尚未开放",
            state="disabled",
            command=self._launch_selected,
            style="Primary.TButton",
        )
        self.run_button.grid(row=0, column=1, sticky="e")

        notebook = ttk.Notebook(content_card, style="App.TNotebook")
        notebook.grid(row=1, column=0, sticky="nsew")

        collection_page = ttk.Frame(notebook, padding=(4, 16), style="Surface.TFrame")
        collection_page.columnconfigure(0, weight=1)
        ttk.Label(collection_page, text="采集类型", style="Field.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 7)
        )
        self.collection_type_box = ttk.Combobox(
            collection_page,
            textvariable=self.collection_type_var,
            state="disabled",
            style="App.TCombobox",
        )
        self.collection_type_box.grid(row=1, column=0, sticky="ew")
        self.collection_type_box.bind("<<ComboboxSelected>>", self._render_summary)

        info_panel = tk.Frame(
            collection_page,
            bg=colors["surface_alt"],
            highlightbackground="#E6DFD4",
            highlightthickness=1,
            padx=20,
            pady=18,
        )
        info_panel.grid(row=2, column=0, sticky="nsew", pady=(18, 0))
        collection_page.rowconfigure(2, weight=1)
        tk.Label(
            info_panel,
            text="采集配置预览",
            bg=colors["surface_alt"],
            fg=colors["ink"],
            font=(self.display_font, 14, "bold"),
        ).pack(anchor="w")
        info_body = tk.Frame(info_panel, bg=colors["surface_alt"])
        info_body.pack(fill="both", expand=True, pady=(10, 0))
        self.collection_text = tk.Text(
            info_body,
            wrap="word",
            state="disabled",
            bg=colors["surface_alt"],
            fg=colors["text"],
            selectbackground=colors["accent"],
            selectforeground="#FFFFFF",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            font=(self.body_font, 10),
        )
        self.collection_text.pack(side="left", fill="both", expand=True)
        collection_scroll = ttk.Scrollbar(
            info_body,
            orient="vertical",
            command=self.collection_text.yview,
        )
        collection_scroll.pack(side="right", fill="y", padx=(10, 0))
        self.collection_text.configure(yscrollcommand=collection_scroll.set)
        self.collection_var.trace_add("write", self._sync_collection_text)
        self._sync_collection_text()
        notebook.add(collection_page, text="  数采  ")

        overview = ttk.Frame(notebook, padding=(4, 16), style="Surface.TFrame")
        notebook.add(overview, text="  项目配置  ")
        overview.columnconfigure(0, weight=1)
        overview.rowconfigure(0, weight=1)
        self.summary = tk.Text(
            overview,
            wrap="none",
            state="disabled",
            bg=colors["surface_alt"],
            fg=colors["text"],
            selectbackground=colors["accent"],
            selectforeground="#FFFFFF",
            insertbackground=colors["ink"],
            relief="flat",
            borderwidth=0,
            padx=16,
            pady=14,
            font=(self.mono_font, 9),
        )
        self.summary.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(overview, orient="vertical", command=self.summary.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        self.summary.configure(yscrollcommand=yscroll.set)

        for title, label in (
            ("推理", "Inference"),
            ("回放", "Rollout"),
            ("DAgger", "DAgger"),
            ("在线强化学习", "Online RL"),
        ):
            page = ttk.Frame(notebook, padding=(20, 24), style="Surface.TFrame")
            ttk.Label(
                page,
                text=(
                    f"{title}后端暂未接入。\n"
                    "共享适配器完成注册与测试后，此页面才会开放。"
                ),
                justify="left",
                style="Muted.TLabel",
            ).pack(anchor="nw")
            notebook.add(page, text=f"  {label}  ")

        status_bar = ttk.Frame(self, style="SurfaceAlt.TFrame", padding=(14, 9))
        status_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        ttk.Label(
            status_bar,
            text="STATUS",
            style="Status.TLabel",
            font=(self.body_font, 8, "bold"),
        ).pack(side="left", padx=(0, 12))
        ttk.Label(status_bar, textvariable=self.status_var, style="Status.TLabel").pack(
            side="left", fill="x", expand=True
        )

    def _load_initial_project(self) -> None:
        if not self.projects:
            self.status_var.set("尚未注册项目，请先使用 ./cjh init-project 创建项目。")
            self.project_box.configure(state="disabled")
            self.mode_box.configure(state="disabled")
            self._set_summary({"workspace": str(self.registry.paths.root), "projects": []})
            return
        self.project_var.set(self.projects[0].project_id)
        self._sync_modes()

    def _on_project_selected(self, _event: object | None = None) -> None:
        self._sync_modes()

    def _on_mode_selected(self, _event: object | None = None) -> None:
        self._sync_collection_types()

    def _sync_modes(self) -> None:
        project = self.project_by_id[self.project_var.get()]
        self.content_title_var.set(f"{project.display_name} 数据采集")
        self.mode_box.configure(values=project.modes)
        self.mode_var.set(project.modes[0])
        self._sync_collection_types()

    def _sync_collection_types(self) -> None:
        project_id = self.project_var.get()
        if not project_id:
            self.collection_type_id_by_label = {}
            self.collection_type_var.set("")
            self.collection_type_box.configure(values=(), state="disabled")
            self._render_summary()
            return
        project = self.project_by_id[project_id]
        collection = project.collection
        if self.mode_var.get() != "human_collect" or collection is None:
            self.collection_type_id_by_label = {}
            self.collection_type_var.set("")
            self.collection_type_box.configure(values=(), state="disabled")
            self._render_summary()
            return

        labels = [f"{item.display_name} ({item.type_id})" for item in collection.types]
        self.collection_type_id_by_label = {
            label: item.type_id for label, item in zip(labels, collection.types)
        }
        self.collection_type_box.configure(values=tuple(labels), state="readonly")
        self.collection_type_var.set("")
        self._render_summary()

    def _selected_collection_type_id(self) -> str | None:
        return self.collection_type_id_by_label.get(self.collection_type_var.get())

    def _render_summary(self, _event: object | None = None) -> None:
        project_id = self.project_var.get()
        if not project_id:
            return
        project = self.project_by_id[project_id]
        selected_mode = self.mode_var.get()
        value = {
            "project": project.raw,
            "project_digest": project.digest,
            "selected_mode": selected_mode,
            "derived_storage": {
                "data_root": str(self.registry.paths.data_root(project_id)),
                "checkpoint_root": str(self.registry.paths.checkpoint_root(project_id)),
                "run_root": str(self.registry.paths.run_root(project_id)),
                "artifact_root": str(self.registry.paths.artifact_root(project_id)),
            },
            "workflow_adapter": None,
            "hardware_access": False,
        }
        if selected_mode == "human_collect" and project.collection is not None:
            from .collection_adapter import collection_preview

            collection_type_id = self._selected_collection_type_id()
            if collection_type_id is None:
                self.run_button.configure(
                    text="请先选择采集类型",
                    state="disabled",
                )
                self.safety_var.set("等待选择")
                self.safety_badge.configure(style="Locked.Badge.TLabel")
                self.collection_var.set(
                    "请先从上方选择硬包裹、软包裹或混合包裹夹取。\n\n"
                    "选择后，这里会显示任务、采集协议、采集相机、训练视图、"
                    "数据集路径以及采集状态。"
                )
                self.status_var.set("需要明确选择一种采集类型，系统不会自动代选。")
                self._set_summary(value)
                return
            preview = collection_preview(
                self.registry, project_id, collection_type_id
            )
            value["workflow_adapter"] = preview
            normal_root = preview["storage"]["normal"]
            blockers = preview["launch_blockers"]
            if preview["launch_ready"]:
                self.run_button.configure(
                    text="打开共享数采 GUI",
                    state="normal",
                )
                self.safety_var.set("可以启动")
                self.safety_badge.configure(style="Safe.Badge.TLabel")
                self.status_var.set(
                    f"{project_id}/{collection_type_id} 已通过检查，可以进入共享数采 GUI。"
                )
            else:
                self.run_button.configure(
                    text="配置不可用",
                    state="disabled",
                )
                self.safety_var.set("需要检查配置")
                self.safety_badge.configure(style="Locked.Badge.TLabel")
                self.status_var.set(
                    f"{project_id}/{collection_type_id} 有 {len(blockers)} 项配置问题。"
                )
            self.collection_var.set(
                "采集类型　"
                + preview["selected_collection_type"]["display_name"]
                + "  ·  "
                + preview["selected_collection_type"]["type_id"]
                + "\n\n任务指令　"
                + preview["task_prompt"]
                + "\n采集协议　"
                + preview["selected_collection_type"]["protocol_id"]
                + "\n成功标准　"
                + preview["selected_collection_type"]["success_definition"]
                + "\n\n数据集名　"
                + preview["dataset_name"]
                + "\n存储路径　"
                + normal_root
                + "\n采集契约　"
                + preview["capture_contract"]["path"]
                + "\n\n采集视频　"
                + ", ".join(
                    preview["camera_contract"]["canonical_video_roles"]
                )
                + "\n训练视图　"
                + preview["camera_contract"]["default_training_view_id"]
                + "\n模型目录　"
                + str(self.registry.paths.checkpoint_root(project_id))
                + "\n\n当前状态　"
                + ("可以开始" if preview["launch_ready"] else "配置不可用")
            )
        else:
            self.run_button.configure(
                text="工作流尚未开放",
                state="disabled",
            )
            self.safety_var.set("不可用")
            self.safety_badge.configure(style="Locked.Badge.TLabel")
            self.collection_var.set("当前模式还没有接入共享工作流适配器。")
            state = "已启用" if project.enabled else "已禁用"
            self.status_var.set(
                f"项目 {project_id} {state}；所选工作流暂不可用。"
            )
        self._set_summary(value)

    def _set_summary(self, value: object) -> None:
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        self.summary.configure(state="disabled")

    def _sync_collection_text(self, *_args: object) -> None:
        if not hasattr(self, "collection_text"):
            return
        self.collection_text.configure(state="normal")
        self.collection_text.delete("1.0", "end")
        self.collection_text.insert("1.0", self.collection_var.get())
        self.collection_text.configure(state="disabled")
        self.collection_text.yview_moveto(0.0)

    def _validate(self) -> None:
        try:
            count = self.registry.validate_all_profiles()
            projects = self.registry.list_projects(include_disabled=True)
        except (PlatformError, OSError, ValueError) as exc:
            messagebox.showerror("配置校验失败", str(exc), parent=self.master)
            return
        messagebox.showinfo(
            "配置校验通过",
            f"已校验 {len(projects)} 个项目和 {count} 份共享配置。",
            parent=self.master,
        )

    def _launch_selected(self) -> None:
        if self.active_workflow:
            return
        project_id = self.project_var.get()
        if not project_id or self.mode_var.get() != "human_collect":
            return
        collection_type_id = self._selected_collection_type_id()
        if collection_type_id is None:
            messagebox.showerror(
                "数采不可用",
                "请先明确选择一种采集类型。",
                parent=self.master,
            )
            return
        from .collection_adapter import collection_preview

        try:
            preview = collection_preview(
                self.registry, project_id, collection_type_id
            )
        except (PlatformError, OSError, ValueError) as exc:
            messagebox.showerror("数采不可用", str(exc), parent=self.master)
            return
        if not preview["launch_ready"]:
            messagebox.showerror(
                "启动检查未通过",
                "请检查以下配置：\n- " + "\n- ".join(preview["launch_blockers"]),
                parent=self.master,
            )
            return
        if not messagebox.askyesno(
            "打开共享数采 GUI",
            f"项目：{project_id}\n"
            f"采集类型：{preview['selected_collection_type']['display_name']} "
            f"({collection_type_id})\n"
            f"任务：{preview['task_prompt']}\n"
            f"协议：{preview['selected_collection_type']['protocol_id']}\n"
            "成功标准："
            f"{preview['selected_collection_type']['success_definition']}\n"
            f"数据集：{preview['storage']['normal']}\n"
            "相机："
            + ", ".join(preview["camera_contract"]["capture_camera_roles"])
            + "\n契约摘要："
            + preview["capture_contract"]["digest"]
            + "\n确认令牌："
            + preview["launch_confirmation_token"]
            + "\n\n"
            "下一步将执行相机/CAN 预检并打开原有的被动数采 GUI。是否继续？",
            parent=self.master,
        ):
            return

        self.active_workflow = True
        self.project_box.configure(state="disabled")
        self.mode_box.configure(state="disabled")
        self.collection_type_box.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.safety_var.set("正在运行")
        self.safety_badge.configure(style="Safe.Badge.TLabel")
        self.status_var.set(
            f"正在为 {project_id}/{collection_type_id} 启动共享数采 GUI……"
        )

        def worker() -> None:
            error: BaseException | None = None
            return_code = 1
            try:
                from .collection_adapter import launch_collection

                return_code = launch_collection(
                    self.registry,
                    project_id,
                    collection_type_id,
                    confirmation=f"{project_id}/{collection_type_id}",
                    confirmation_token=preview["launch_confirmation_token"],
                )
            except BaseException as exc:
                error = exc
            self.workflow_results.put(
                (project_id, collection_type_id, return_code, error)
            )

        threading.Thread(target=worker, name="collection-launch", daemon=False).start()
        self.master.after(200, self._poll_workflow_result)

    def _poll_workflow_result(self) -> None:
        try:
            project_id, collection_type_id, return_code, error = (
                self.workflow_results.get_nowait()
            )
        except queue.Empty:
            if self.active_workflow:
                self.master.after(200, self._poll_workflow_result)
            return
        self._collection_finished(
            project_id, collection_type_id, return_code, error
        )

    def _collection_finished(
        self,
        project_id: str,
        collection_type_id: str,
        return_code: int,
        error: BaseException | None,
    ) -> None:
        self.active_workflow = False
        self.project_box.configure(state="readonly")
        self.mode_box.configure(state="readonly")
        self.collection_type_box.configure(state="readonly")
        self._render_summary()
        if error is not None:
            messagebox.showerror("数采运行失败", str(error), parent=self.master)
            return
        if return_code != 0:
            messagebox.showerror(
                "数采 GUI 已退出",
                f"共享数采 GUI 的退出码为 {return_code}。",
                parent=self.master,
            )
            return
        messagebox.showinfo(
            "数采已结束",
            f"{project_id}/{collection_type_id} 的共享数采 GUI 已正常关闭。",
            parent=self.master,
        )

    def _on_close(self) -> None:
        if self.active_workflow:
            messagebox.showwarning(
                "工作流正在运行",
                "请先关闭数采 GUI 并等待工作流结束，再关闭控制中心。",
                parent=self.master,
            )
            return
        self.master.destroy()


def launch_gui() -> None:
    root = tk.Tk()
    ControlCenter(root)
    root.mainloop()
