"""Build a portable Chinese results page from verified aggregate outputs."""
import argparse
import base64
import csv
import json
from pathlib import Path


def build(root):
    summary = root/'summary'
    audit = json.loads((root/'selection.json').read_text())
    verified = json.loads((summary/'verified.json').read_text())
    x = len(audit['selected']['cola'])
    tasks = ['cola','bowl','drawer','cube']
    rows = {(row['robot'],row['task']):row for row in verified['rows']}
    with (summary/'arms.csv').open() as f:
        arms = list(csv.DictReader(f))

    def img(name):
        data = base64.b64encode((summary/name).read_bytes()).decode()
        return f'<img alt="{name}" src="data:image/{"png" if name.endswith("png") else "jpeg"};base64,{data}">'

    html = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EgoAir · TATE 实验结果</title>
<style>
body{background:#f2f5f5;color:#173143;font:16px/1.65 system-ui;margin:auto;max-width:1080px;padding:4vw}
header{padding:24px 0}h1{font-size:clamp(25px,4vw,45px);margin:0}h2{margin:0 0 10px;font-size:22px}
section{background:white;padding:3%;margin-bottom:22px;border-radius:14px;overflow:auto}
img{width:100%;height:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #e2e8ea}th:first-child,td:first-child{text-align:left}
th,small{color:#45606c;font-weight:500}strong,b{color:#006883}summary{cursor:pointer;font-weight:bold}
button{border:1px solid #006883;color:#006883;border-radius:24px;padding:9px 24px;background:white;cursor:pointer}
button[aria-pressed=true]{background:#006883;color:white}details{margin-top:16px}p{margin:10px 0 17px}
</style><header><b>TATE　/　EgoAir　·　2026.12.18</b><h1>头戴相机轨迹与机器人示范的分布比较</h1>"""
    html += f"""四项任务各选 {x} 条，共 {4*x} 条。两台机器人使用相同的 EgoAir 样本，已核验 {verified['native_files']} 条单臂输出。</header>
<section><h2>样本筛选</h2><table><tr><th>任务</th><th>录制</th><th>已重建</th><th>通过检查</th><th>入选</th></tr>"""
    catalog = json.loads((root.parent/'catalog/tasks.json').read_text())
    for task in tasks:
        n = len(catalog[task])
        html += f"<tr><td>{task.title()}</td><td>{n+int(task=='bowl')}</td><td>{n}</td><td>{len(audit['eligible'][task])}</td><td>{x}</td></tr>"
    html += """</table><p>两条设备测试未计入。Bowl 122109 缺少元数据且视频索引不完整。Cola 113746 根据左目视频补标了左手抓取的第 440–529 帧。其余抓取事件来自手部预测。按固定种子 1218 排序后，每项任务取相同数量。</p>
<details><summary>查看入选录制的时间编号</summary>"""
    for task in tasks:
        html+=f"<p>{task.title()}　"+" · ".join(n[-6:] for n in audit['selected'][task])+"</p>"
    html+="""</details></section><section><h2>留出机器人示范上的位姿分布</h2>
<p>以任务阶段对齐轨迹，等距采样 21 个位姿点，位置和旋转各占一半权重。双臂按同一次录制拼接。下表为 MMD² × 1000，越低表示样本分布越接近。每个任务、每台机器人用 20 条遥操作示范拟合，其余示范留出。</p>
<p><button aria-pressed="true" onclick="show(0)">ARX</button> <button aria-pressed="false" onclick="show(1)">PiPER-X</button></p>"""
    for j,robot in enumerate(['ARX','PiPER-X']):
        html+=f'''<article {"hidden" if j else ""}><h2>{robot} · MMD² × 1000</h2>
<p>变换前使用已补偿头部运动的夹爪位姿，固定在各自首个有效相机坐标系。变换后与留出示范均使用机器人基座坐标系。<strong>变换前的分数包含坐标原点和轴向差异，降幅不能单独衡量动作形状的改善。</strong></p>
<table><tr><th>任务</th><th>留出数</th><th style="color:#7148a5">变换前</th><th>变换后</th><th>降幅</th><th>去掉场景特征</th></tr>'''
        for task in tasks:
            v = rows[robot,task]
            reduction = 1-v['TATE']/v['without_TATE']
            html+=f"""<tr><td>{task.title()}</td><td>{v['holdout']}</td><td style="color:#7148a5">{v['without_TATE']:.2f}</td>
<td><b>{v['TATE']:.2f}</b></td><td>{reduction:.1%}</td><td>{v['no_scene']:.2f}</td></tr>"""
        html+=f"""</table><small>各列使用相同的 {x} 条 EgoAir 录制和全部留出示范。去掉场景特征的对照仍然使用 TATE。</small>
<details><summary>等量抽样的 MMD² × 1000</summary><p>每组 {x} 条，随机抽样 200 次取平均，其中真机两组互不重叠。</p>
<table><tr><th>任务</th><th>变换前</th><th>变换后</th><th>真机互比</th></tr>"""
        for task in tasks:
            v = rows[robot,task]
            html+=f"""<tr><td>{task.title()}</td><td>{v['without_TATE_balanced']:.2f}</td>
<td>{v['TATE_balanced']:.2f}</td><td>{v['real_real_balanced']:.2f}</td></tr>"""
        html+="""</table></details><h2 style="margin-top:32px">三组轨迹同图对比</h2>
<p>紫色实线为补偿头部运动后的原始轨迹，蓝绿色实线为 TATE 变换后的轨迹，橙色虚线为留出真机示范。曲线表示均值，阴影为均值上下一个标准差。每个子图共用同一刻度。紫线以初始相机为参考，另两条以机器人基座为参考，曲线间距不能直接作为空间误差。</p>"""
        html+=img(robot+'_overlay.png')
        html+="""<details><summary>查看单条轨迹与分组放大图</summary><h2 style="margin-top:32px">变换前 · 固定初始相机坐标系</h2>
<p>紫色细线为每条录制的夹爪轨迹，粗线为均值，阴影为一个标准差。横轴为任务阶段，纵轴单位为毫米。双臂任务按 ARX 的 4 个或 PiPER-X 的 3 个开合事件划分阶段，因此两组图对同一原始轨迹的时间采样不同。</p>"""
        html+=img(robot+'_raw.png')
        html+="""<h2>变换后 · 机器人基座坐标系</h2><p>蓝色为 TATE 变换后的轨迹，橙色为留出机器人示范。ARX 使用法兰，PiPER-X 使用夹持中心 TCP。前后两幅图的纵轴分别缩放。</p>"""
        html+=img(robot+'.png')+'</details>'
        html+='<details><summary>逐臂均值曲线差异</summary><table><tr><th>任务与手臂</th><th>位置（毫米）</th><th>旋转（度）</th></tr>'
        for a in arms:
            if a['robot']==robot:
                html+=f"""<tr><td>{a['task'].title()} · {a['side']}</td><td>{float(a['mean_path_distance_mm']):.2f}</td><td>{float(a['mean_rotation_distance_deg']):.2f}</td></tr>"""
        html+='</table></details></article>'
    html+='''</section><section><h2>左目关键点抽查</h2><p>每个任务取一条入选录制。蓝色为左手，绿色为右手，红点为拇指和食指指尖。</p>'''+img('preview.jpg')
    html+='''</section><section><h2>如何解读结果</h2>左目视频按 30 Hz 重建。设备 SLAM 在各录制内提供固定世界坐标系，拟合前统一参考各自的首个有效相机位姿。场景特征采用初始画面中物体与目标的相对位置，两域分别标准化。不同录制没有共用一个物理桌面原点。入选的人类示范参与了变换拟合，机器人留出示范未参与。结果只描述离线分布差异，不能推断逐条误差、策略泛化或真机成功率。</section>
<script>function show(i){document.querySelectorAll('article').forEach((a,j)=>a.hidden=i!==j);document.querySelectorAll('button').forEach((a,j)=>a.setAttribute('aria-pressed',i===j))}</script></html>'''
    (summary/'report.html').write_text(html)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    build(p.parse_args().root)
