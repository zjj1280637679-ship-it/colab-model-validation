"""Make the Chinese audit note. Run in direct/ with WeasyPrint and Noto Sans CJK SC."""
from pathlib import Path
import csv,json,sys
from statistics import mean
import weasyprint
def get(path):return json.loads(Path(path).read_text())
def rows(path):return list(csv.DictReader(open(path)))
def p(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.1f}'
def interval(z):return ' 至 '.join(pp(x)for x in z['ci'])
def two(z):return ' 至 '.join(f'{x:+.3f}' for x in z['ci'])
def pv(x):return '&lt;0.001' if x<.001 else f'{x:.3f}'
def table(headers,body):
 return '<table><thead><tr>'+''.join(f'<th>{x}</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>'for x in r)+'</tr>'for r in body)+'</tbody></table>'
def page(n,tag,title):
 return f'<section><header><span>视觉记忆与人脸重建　 /　{tag}</span><b>2026.12.27　　0{n} / 04</b></header><h1>{title}</h1>'
def img(name):return Path('examples/'+name+'.png').resolve().as_uri()
def figure(items):
 return '<div class="images">'+''.join(f'<div><img src="{img(path)}"><b>{name}</b><br><code>{value}</code></div>'for name,path,value in items)+'</div>'
names={'A':'定性文字','D':'定性文字＋查表','W':'英文数词','N':'数字句子','B':'代码'}
s=get('score/summary.json'); w=get('score/wider.json')
M={a:z['means'] for a,z in s['arms'].items()};Q=w['means'];R=rows('score/raw.csv')
one={r['arm']:r for r in R if r['display']==r['rep']=='0'}
P=s['paired']['B-A'];G=w['contrasts']['B-A']
css="""
@page{margin:0;size:800px 1150px}*{box-sizing:border-box}body{font:17px/1.6 'Noto Sans CJK SC',sans-serif;color:#132e42;margin:0;font-variant-numeric:tabular-nums}section{width:800px;height:1150px;padding:42px 48px;break-after:page}section:last-child{break-after:auto}header{display:flex;justify-content:space-between;border-bottom:2px solid #136861;color:#136861;padding-bottom:11px;font-size:14px;letter-spacing:.6px}h1{font-size:32px;line-height:1.36;letter-spacing:-1px;margin:20px 0 13px}p{margin:10px 0 12px}h2{font-size:20px;margin:20px 0 8px}strong{color:#0c685f}.box{padding:15px 18px;background:#e4f4ef;border-left:4px solid #13806d;margin:15px 0 14px}.warm{padding:12px 17px;background:#fbf2e2;border-left:4px solid #bb8030;margin:16px 0}table{width:100%;border-collapse:collapse;font-size:15px;margin:9px 0 12px}th,td{text-align:right;padding:6px 7px;border-bottom:1px solid #d9e2e9}th{background:#eef4f7;color:#365665}th:first-child,td:first-child{text-align:left}tbody tr:last-child{font-weight:bold;color:#0b695e}.small{font-size:14.5px;color:#4f6574;line-height:1.6}.images{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center;font-size:14px}.images img{width:100%;display:block;margin:0 0 5px}code{font-family:'DejaVu Sans Mono',monospace;font-size:14px}.stat{font-weight:650;color:#0e7567}.sample{padding:11px 16px;background:#eff4f7;font-size:15px;line-height:1.6;overflow-wrap:break-word}.sample p{margin:4px 0 5px}hr{border:0;border-bottom:1px solid #cedae2;margin:16px 0}
"""
h='<!doctype html><html lang="zh"><meta charset="utf-8"><style>'+css+'</style><body>'
h+=page(1,'固定观察值','同样的估计，换一种笔记会丢多少？')
h+='<p>直接看图的 18 批重建全部出现同批同脸（第 3 页）。单独测试笔记时，先用模板匹配估计五项上半脸参数，再用不同格式交给 Qwen3-VL-2B-Instruct 读回。下半脸固定。每组 16 张合成人脸、6 个种子。</p>'
h+='<div class="box"><strong>数字句子和代码均保留了 480 / 480 个数值。</strong> 对于相同的视觉估计，两者得到的 96 个完整人脸模型逐个相同。按形容词读回则保留了 72 / 480 个数值。</div>'
h+=table(['笔记格式','单项读回','五项全对','十项真值命中','各项平均误差'],[[names[a],p(M[a]['retain']),str(s['arms'][a]['counts']['exact5'])+'/96',p(M[a]['fullhit']),f"{M[a]['mae_full']:.3f} 档"]for a in 'ADWNB'])
h+='<p class="small">“读回”对照初始估计，“真值命中”对照实际造脸参数。每项九档。查表组附完整词义对照，英文数词组用 five 这样的单词，均为第一次对比后的追加检查。</p>'
h+='<h2>同一张脸的三次渲染</h2>'
h+=figure([('生成目标','truth',one['A']['gt']),('定性文字','score_A',one['A']['est']),('数字句子与代码','score_B',one['B']['est'])])
h+='<p class="small">固定展示第 1 轮第 1 张脸。下面十位数字为各项参数，前五位描述上半脸。图像由同一人脸网格与相机渲染。对话中的模型只见局部截图或笔记。</p>'
h+='<p>初始估计中，上半脸只有 53.8% 的参数正确，下半脸为 78.8%。即使传递过程完全准确，也没有一张脸十项全部吻合。记录能保存观察，也会保存观察时的错误。</p></section>'
h+=page(2,'交叉验证','最相似的脸全认错了，还能看出差别吗？')
h+='<p>对每一张重建脸，用两种规则分别排名。图像识别用 buffalo_l 的人脸向量，几何判别用 468 个对应顶点的均方根距离。两个判别器共享样本和重建结果。</p>'
h+='<h2>首选命中率　·　固定观察值</h2>'
h+=table(['笔记格式','近邻 33 图像','近邻 33 几何','全库 128 图像','全库 128 几何'],[[names[a],p(M[a]['arc33_hit']),p(M[a]['geo33_hit']),p(Q[a]['arc128_hit']),p(Q[a]['geo128_hit'])]for a in 'ADWNB'])
h+='<p class="small">近邻图库只改变目标的四个参数，每个偏移一档。全库包含 128 张独立生成的脸。虽然人数更多，脸之间通常更容易区分。将目标原始参数送入流程，两个图库和两种判别都能认对 16/16。</p>'
h+='<div class="warm">原定近邻图像识别所有组均为零，无法分辨好坏。几何命中从 0% 到 25% 只靠 4 张脸重复命中，按身份翻转符号检验得到 p = 0.125。不能把 24 次成功当成 24 张独立的人脸。</div>'
h+='<h2>探索性复核　·　数字记录相对定性文字</h2>'
h+=table(['差值指标','平均差值','95% 配对区间','身份检验 p'],[[label,pp(z['delta']),interval(z),pv(z['p_id'])]for label,z in [('单项读回率',P['retain']),('近邻图像胜过的候选比例',G['arc33_win']),('全库图像首选命中率',G['arc128_hit']),('全库几何首选命中率',G['geo128_hit'])]])
h+='<p class="small">差值与区间用百分点表示。对 16 张脸和 6 个种子分别有放回重抽 30,000 次，保留同一张脸同一轮的配对。检验按身份聚合后枚举双侧符号翻转，未做多重比较校正。</p>'
h+='<p>近邻图像里，正确目标的平均名次由 14.59 提升到 7.94。它平均排在 78.3% 的干扰脸之前，定性文字为 57.5%。两项排名分析及全库测试是在看到近邻全零之后追加的。</p>'
h+='<p class="small">更严的 17 选 1 和单项相差一级的结果在数据包内。单项图库改变光照后，原始真值也只认对 10/16，同光照时恢复到 16/16。</p></section>'
v=get('native_score/summary.json');vw=get('native_score/wider.json');sh=get('shuffle.json')
nm=v['metrics'];eff=v['efficiency'];nr=vw['means'];vs=sh['native_score'];vp=v['contrasts']
h+=page(3,'端到端重跑','直接看图时，模型能分清这 16 张脸吗？')
h+='<p>第一阶段同时看上半脸参考图与 16 张局部截图，在指定格式内自行写笔记。第二阶段新建会话，只看这些笔记、下半脸参考图与下半脸截图。每轮重新打乱顺序，各组使用相同的视图和种子。这里没有模板替模型估计参数。</p>'
h+='<h2>每轮模型实际产生了几种不同的上半脸判断</h2>'
h+=table(['笔记格式','第 1 轮','第 2 轮','第 3 轮','第 4 轮','第 5 轮','第 6 轮'],[[names[a]]+list(map(str,vs[a]['written_upper']['unique_per_run']))for a in 'ANB'])
nflat=sum(vs[a]['written_upper']['unique_per_run'].count(1) for a in 'ANB')
fflat=sum(vs[a]['all']['unique_per_run'].count(1) for a in 'ANB')
h+=f'<div class="warm">在 18 批笔记中，{nflat} 批为该批所有人写下完全相同的五项估计。最终输出有 {fflat} 批的十项参数整批相同。即使原样复制笔记，重复值也不足以区分这些脸。</div>'
h+=table(['笔记格式','单项读回','十项命中','近邻图像','近邻几何','全库图像','全库几何'],[[names[a],p(nm[a]['retain']),p(nm[a]['fullhit']),p(nm[a]['arc33_hit']),p(nm[a]['geo33_hit']),p(nr[a]['arc128_hit']),p(nr[a]['geo128_hit'])]for a in 'ANB'])
h+='<h2>如果打乱身份，误差会增加多少？</h2>'
h+=table(['笔记格式','实际误差','打乱后误差','误差增加','置换 p'],[[names[a],f"{d['mae']:.3f}",f"{d['shuffle_mae']:.3f}",f"{round(d['benefit'],6)+0.:.3f}",pv(d['p_one'])]for a in 'ANB' for d in [vs[a]['all']]])
h+='<p class="small">按十项参数的平均绝对误差比较，单位为档。将身份与完整预测的对应关系随机打乱，跨轮保持同一置换，50,000 次。此项为看到重复笔记后增加的单侧检查，检验个体信息，不直接比较组间差值。</p>'
h+='<p>另把 16 张脸的上、下半部逐一输入，去掉参考拼图，每次只答五个数字。160 项仅命中 17 项。实际误差 2.331 档，打乱后 2.334 档，置换 p = 0.524。</p>'
h+='<p class="small">本轮没有足够证据把端到端成绩解释为某种笔记更擅长重建个体。截图分辨率、小模型、量化、固定语法和批量重复都可能影响结果，本实验没有逐一分离。</p></section>'
h+=page(4,'如何解释结果','关掉显式推理，究竟控制了什么？')
h+='<p>上一轮子代理的最低推理档位为 low。本轮改用本地 Qwen3-VL-2B-Instruct，语言部分 Q4_K_M、视觉投影 Q8_0。运行参数为 <code>--reasoning off</code> 与 <code>--reasoning-budget 0</code>，日志确认 <code>thinking = 0</code>。</p>'
h+='<div class="box">每次调用只有一条用户消息，未启用工具。响应只允许笔记或最终数字，没有额外的草稿输出。这个设置无法检验隐藏层是否进行了数值或形式化计算。更换过模型，也不能从两轮差异估算关闭思考的因果效果。</div>'
h+='<h2>实际送入读回模型的三种笔记</h2><div class="sample">'
for a in 'ANB':
 t=get(f'results/{a}00_0.json')
 h+=f'<p><strong>{names[a]}</strong>　{t["note"]}　→　<code>{t["out"]}</code></p>'
h+='</div>'
h+='<p>这张脸的初始估计为 <code>55377</code>，真实值为 <code>43377</code>。五种格式都能用事先定义的词典或数字解析器复原全部 16 组估计。定性词要转成档位，数字格式可以直接照抄。两者的读回负担不同。</p>'
h+='<h2>格式的长度成本</h2>'
h+=table(['笔记格式','受控输入 token / 张','端到端笔记 token / 批','端到端总 token / 批'],[[names[a],f"{mean(get(q)['usage']['prompt_tokens']for q in Path('results').glob(a+'*.json')):.1f}",f"{eff[a]['writer_output']:.1f}",f"{eff[a]['total_tokens']:.1f}"] for a in 'ANB'])
h+='<p class="small">上表为服务端记录，受控输入包括共同指令。端到端为每批 16 张的轮均值，总量含图片、两次输入与两次输出。不能把 token 节约直接换算成相同比例的耗时或相同质量下的效率。</p>'
h+='<p class="small">补测和端到端各发生一次服务中断。两次均按原种子续跑缺失的请求，保留了全部已经生成的完整回答。</p>'
h+='<p class="small">复核请看数据包中的 METHOD.md、direct/score、direct/native_score 与 direct/logs。可运行离线核对脚本。模型与人脸识别权重未打包。仅使用合成形状，没有训练权重或使用真人身份。</p></section></body></html>'
Path('_direct_report.html').write_text(h)
weasyprint.HTML(filename='_direct_report.html').write_pdf(sys.argv[1] if len(sys.argv)>1 else '无思考人脸建模_实验报告.pdf')
