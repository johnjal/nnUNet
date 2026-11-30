import sys,json,pickle,collections
from pathlib import Path
sys.path.insert(0,str(Path('tmp/pdfs/deps').resolve()))
import numpy as np,nibabel as nib,blosc2
from PIL import Image,ImageDraw,ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image as RLImage
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
r=Path('/Users/min/Projects/amos-data');pr=r/'nnUNet_preprocessed_train50val10_seed12345/Dataset620_AMOSMRI';folder=pr/'nnUNetPlansAMOSMRI8GBBS2_3d_fullres';raw=r/'nnUNet_raw/Dataset620_AMOSMRI';name='amos_0544'
ni=nib.load(raw/'imagesTr'/f'{name}_0000.nii.gz'); ng=nib.load(raw/'labelsTr'/f'{name}.nii.gz')
a=ni.as_reoriented(nib.orientations.io_orientation(ni.affine)).get_fdata().transpose(2,1,0)
b=ng.as_reoriented(nib.orientations.io_orientation(ng.affine)).get_fdata().transpose(2,1,0)
c=blosc2.open(str(folder/f'{name}.b2nd'),mode='r')[:][0];d=blosc2.open(str(folder/f'{name}_seg.b2nd'),mode='r')[:][0]
z=max(range(b.shape[0]),key=lambda i:(len(np.unique(b[i])),np.count_nonzero(b[i])));nz=z
font='/System/Library/Fonts/Supplemental/AppleGothic.ttf'
labels=['배경','비장','우측 신장','좌측 신장','담낭','식도','간','위','대동맥','하대정맥','췌장','우측 부신','좌측 부신','십이지장','방광','전립선 / 자궁']
eng=['Background','Spleen','Right kidney','Left kidney','Gallbladder','Esophagus','Liver','Stomach','Aorta','Inferior vena cava','Pancreas','Right adrenal','Left adrenal','Duodenum','Bladder','Prostate / uterus']
hexes=['#000000','#e85d75','#4796e6','#78c0e0','#f6ae2d','#a781d5','#e76f51','#65b891','#f94144','#577590','#f4cf58','#bc80bd','#8dd3c7','#ff9f80','#b5bd61','#cbb8ef']
from PIL import ImageColor
cols={i:ImageColor.getrgb(h) for i,h in enumerate(hexes)}
f=ImageFont.truetype(font,25);sm=ImageFont.truetype(font,21)
# Reuse the verified dimensioned comparison layout, with a common voxel display scale.
src=Path('tmp/pdfs/build_acdc.py').read_text();seg=src[src.index("fig=Image.new('RGB',(1760,610)"):src.index('pdfmetrics.registerFont')]
seg=seg.replace("cols={1:(46,139,235),2:(247,164,47),3:(229,73,98)}",'').replace('scale=1.15','scale=0.50')
seg=seg[:seg.index('for i,(lab,text) in enumerate([(1,')]+"dr.text((880,575),'라벨 색상과 전체 목록은 3쪽 참조 · 검정색은 배경 또는 무효 영역',font=label_font,fill='#17324d',anchor='mm')\nfig.save('output/pdf/AMOS_preprocessing_example.png')\n"
exec(seg)
pdfmetrics.registerFont(TTFont('K',font))
styles={k:ParagraphStyle(k,fontName='K',fontSize=size,leading=lead,spaceAfter=after,spaceBefore=before,wordWrap='CJK',textColor=colors.HexColor(col)) for k,size,lead,after,before,col in [('title',23,31,12,0,'#12344b'),('sub',10,15,13,0,'#617385'),('h',13,19,6,12,'#116b78'),('p',10,15,7,0,'#172b3a'),('small',8,12,6,0,'#516173')]}
story=[]
def p(t,s='p'):story.append(Paragraph(t,styles[s]))
def table(rows,widths):
 t=Table([[Paragraph(x,styles['p'] if j==0 else styles['small']) for x in row] for j,row in enumerate(rows)],colWidths=widths)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eff2')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#d7e0e7'))]));story.append(t)
p('AMOS 데이터셋과 실험 구성','title');p('복부 MRI 다장기 분할 | 데이터 범위 · 실제 분할 · 전처리 · 정답 라벨','sub')
p('01  데이터셋 개요와 연구 활용','h')
p('AMOS(Abdominal Multi-Organ Segmentation)는 여러 기관과 촬영 장비에서 수집한 복부 다장기 분할 데이터셋이다. AMOS22 원 논문 기준으로 서로 다른 600명의 CT 500건과 MRI 100건으로 구성되며, 복셀 단위의 15개 장기·구조 정답을 제공한다. 본 문서는 AMOS22의 MRI 실험을 다루며, 확장 데이터인 AMOS-MM은 포함하지 않는다. [1]')
p('정답은 MRI와 같은 3차원 격자의 분할 마스크로, 각 복셀에 하나의 정수 라벨을 저장한다. 배경은 0이며, 1~15는 비장, 우측 신장, 좌측 신장, 담낭, 식도, 간, 위, 대동맥, 하대정맥, 췌장, 우측 부신, 좌측 부신, 십이지장, 방광, 전립선/자궁에 순서대로 대응한다. 즉 배경을 포함해 총 16종이며, 전립선과 자궁은 15번 라벨을 공유한다. 영상의 촬영 범위와 해부학적 조건에 따라 모든 라벨이 각 영상에 나타나는 것은 아니다. 전체 라벨 도식은 3쪽에 제시했다. [1, 4]')
p('MRI의 공식 분할은 학습 40건, 검증 20건, 시험 40건이다. 시험 40건은 학습에서 관찰한 장비의 11건(ID)과 새로운 장비의 29건(OOD)으로 구성되어, 장비 차이에 대한 일반화도 평가하도록 설계되었다. [1]')
p('AMOS 원 논문은 다장기 분할과 전이학습에 활용했고, nnU-Net Revisited는 AMOS2022 post-challenge Task 2의 360개 볼륨을 5-fold로 비교했다. Show and Segment(CVPR 2025)도 CT·MRI 양쪽을 사용한다. 따라서 선행 연구의 활용 사례는 풍부하지만, 우리 MRI 60건의 단일 분할과 동일한 조건은 아니다. [1–3]')
p('02  우리 실험의 데이터와 분할','h')
table([['항목','실제 저장된 실험 설정'],['사용 범위','공식 MRI 학습 40건 + 검증 20건 = MRI 60건 및 정답 60개'],['현재 학습 / 검증','학습 50건 / 검증 10건, 고정된 무작위 분할'],['재분할 방법','공식 학습 40건 유지 + 공식 검증 20건 중 10건을 학습에 편입'],['제외 범위','CT 500건과 공식 MRI 시험 40건'],['압축 원본 용량','MRI 60개 + 정답 60개 합계 786,163,808 bytes<br/>약 786.2 MB (749.7 MiB), 중복 링크를 제외한 1세트 기준'],['학습 설정','3D U-Net · 250 epoch · batch 2 · FP32 · 증강 OFF']],[105,406])
p('이 실험은 학습 50건·검증 10건의 단일 분할로 수행했으며, 5-fold 교차검증을 적용하지 않았다. 공식 분할을 변경했으므로 현재 결과는 내부 검증 성능이며 공식 시험 성능이 아니다. [4]')
p('MRI 부분집합만 사용하여 전체 CT·MRI를 다루는 것보다 다운로드·저장 부담을 줄였고, 전처리 데이터를 재사용할 수 있었다. 다만 현재 실험은 무증강 조건의 단일 실험이므로, 그 결과만으로 증강 효과 비교를 완료했다고 해석하지 않는다. [4]')
p('03  원본 크기의 차이','h')
p('로컬 MRI 60건의 NIfTI 저장 축별 범위는 X 192~576, Y 60~468, Z 64~512 복셀이다. 축별 범위는 서로 독립적이며, 촬영 방향이 달라 저장 축을 모두 동일한 해부학적 방향으로 해석할 수 없다. 방향 정렬과 간격 통일 후에도 볼륨 크기는 달라지므로 고정 크기 패치를 추출한다. [4]')
story.append(PageBreak())
p('전처리와 실제 데이터 예시','title');p('3차원 MRI 전처리 | 아래 크기는 깊이(Z) × 세로(Y) × 가로(X) 순서','sub')
p('04  공통 전처리와 학습 입력','h')
for t in ['① 방향 정렬: 촬영 방향이 서로 다른 MRI와 정답을 공통된 방향으로 맞췄다. 예측 결과를 원래 영상의 위치와 방향으로 되돌릴 수 있도록 원본 좌표 정보도 보존했다.', '② 빈 바깥 영역 제거: 0이 아닌 영상 영역을 감싸는 범위로 MRI와 정답을 함께 잘랐다. 정답으로 장기만 잘라내는 방식은 아니다.', '③ 밝기 정규화: 잘라낸 각 MRI 전체에 Z-score 정규화를 적용했다. 영상별 평균을 빼고 표준편차로 나누며, 정답의 정수 라벨은 정규화하지 않는다.', '④ 복셀 간격 통일: MRI와 정답을 3.0 × 1.1875 × 1.1875 mm 간격으로 재표본화했다. 영상과 마스크에 각각 적합한 보간을 적용하며, 마스크는 이산 라벨을 유지한다.', '⑤ 패치 추출: 학습 입력은 48 × 160 × 224 복셀, 배치 크기는 2이다. 전체 볼륨을 이 크기로 강제 변형하지 않고 패치를 추출하며 필요한 경우 패딩한다. 무증강 조건에서도 패치 추출과 전경 샘플링은 유지한다. [4]']:p(t)
p('05  실제 예시: amos_0544 (검증 사례)','h')
story.append(RLImage('output/pdf/AMOS_preprocessing_example.png',width=511,height=177.1))
p(f'원본 72 × 468 × 576 → 빈 영역 제거 72 × 462 × 575 → 전처리 72 × 270 × 336 복셀. 간격은 3 × 0.6944 × 0.6944 mm에서 3 × 1.1875 × 1.1875 mm로 변경되었다. 이 예시에서는 Z 방향의 슬라이스 수가 유지되었다.','small')
p(f'원본 및 저장된 전처리 배열에서 같은 위치의 z={z} 슬라이스(0부터 시작)를 읽었다. 위쪽·왼쪽 치수선은 X·Y 복셀 수, 아래쪽은 Z와 전체 크기다. 네 패널은 복셀당 동일 표시 배율을 사용한다. 복셀 간격이 달라 물리적 길이의 동일 배율 비교는 아니다. MRI 밝기는 각 패널의 1~99백분위로 표시했다. 정답은 예측 결과가 아니며, 한 슬라이스에 모든 장기가 나타나는 것은 아니다.','small')
p('평가 시 유의점','h');p('정답 체계는 배경을 포함해 총 16종이다. 현재 검증 10건의 저장된 평가에서는 방광과 전립선/자궁이 정답·예측 모두에 없어 NaN으로 제외되었고, 13개 장기의 평균을 보고했다. 15개 장기 전체 평균을 보고한 연구와 직접 같은 수치로 비교하지 않는다. [4]','small')
story.append(PageBreak())
p('데이터 구성과 정답 라벨','title');p('공식 분할과 우리 실험의 재분할 · 배경을 포함한 전체 16종','sub')
# Unified flow + categorical label diagram.
im=Image.new('RGB',(1533,1510),'white');dr=ImageDraw.Draw(im)
ft=lambda n:ImageFont.truetype(font,n)
def tx(x,y,t,n=27,col='#12344b'):dr.text((x,y),t,font=ft(n),fill=col,anchor='mm')
def box(x,y,w,h,lines,bg='#edf4f6'):
 dr.rounded_rectangle((x,y,x+w,y+h),radius=13,fill=bg,outline='#cedee5',width=2)
 for i,t in enumerate(lines):tx(x+w/2,y+h/2+(i-(len(lines)-1)/2)*34,t)
def ar(x,y,xx,yy):
 dr.line((x,y,xx,yy),fill='#8da6b5',width=4);dr.polygon([(xx,yy),(xx-8,yy-13),(xx+8,yy-13)],fill='#8da6b5')
box(10,0,1513,65,['AMOS22 전체 600건 = CT 500건 + MRI 100건'])
box(10,100,360,100,['CT 500건','본 실험 미사용'],'#f2f3f5');box(400,100,1123,100,['MRI 100건: 공식 학습 40 / 검증 20 / 시험 40'])
ar(960,200,960,233)
box(400,240,720,100,['공식 학습 40 + 공식 검증 20','정답이 있는 MRI 60건 사용'],'#def0ed');box(1140,240,383,100,['공식 시험 40건','미사용'],'#f2f3f5')
ar(760,340,760,375)
box(400,382,720,105,['공식 검증 중 10건을 학습으로 이동','학습 50 / 검증 10 · 고정된 무작위 분할'],'#e6effb')
tx(766,525,'학습 50건 · 검증 10건의 단일 분할 실험 (5-fold 평가 아님)',26,'#116b78')
dr.line((10,558,1523,558),fill='#d7e0e7',width=2)
tx(766,596,'정답 마스크: 복셀마다 아래 정수 라벨 중 하나를 저장',31,'#116b78')
counts=collections.Counter()
for fp in folder.glob('*.pkl'):counts.update(set(pickle.load(open(fp,'rb'))['present_labels']))
for i in range(16):
 row,col=divmod(i,4);x=10+383*col;y=633+195*row
 dr.rounded_rectangle((x,y,x+363,y+178),radius=12,fill='#f3f6f9',outline='#d7e0e7',width=2)
 dr.rectangle((x+16,y+18,x+45,y+47),fill=cols[i]);tx(x+190,y+33,f'{i:02d}  {labels[i]}',27)
 tx(x+181,y+80,eng[i],23,'#617385');tx(x+181,y+125,f'전처리 정답에서 {counts[i]} / 60건',22,'#617385')
tx(766,1455,'카드 크기는 복셀 비율을 뜻하지 않음 · 라벨별 존재 건수는 저장된 전처리 메타데이터 기준',23,'#617385')
im.save('output/pdf/AMOS_dataset_labels_overview.png');story.append(RLImage('output/pdf/AMOS_dataset_labels_overview.png',width=511,height=503.33))
p('15번은 전립선과 자궁을 하나로 묶은 라벨이다. 배경 0은 분할 대상 외 영역이다. 전처리 과정에서 구분한 영상 바깥의 무효 영역은 장기 라벨에 포함하지 않는다. [4]','small')
p('출처 및 확인 자료','h')
p('[1] Ji et al. AMOS, NeurIPS 2022. <link href="https://proceedings.neurips.cc/paper_files/paper/2022/hash/ee604e1bedbd069d9fc9328b7b9584be-Abstract-Datasets_and_Benchmarks.html" color="#116b78">원 논문</link> (Table 2: 공식 분할).<br/>[2] Isensee et al. nnU-Net Revisited, 2024. <link href="https://arxiv.org/html/2404.09556v2" color="#116b78">논문 §3.2</link>.<br/>[3] Gao et al. Show and Segment, CVPR 2025. <link href="https://openaccess.thecvf.com/content/CVPR2025/supplemental/Gao_Show_and_Segment_CVPR_2025_supplemental.pdf" color="#116b78">보충자료</link>.<br/>[4] 본 실험의 원본 MRI·정답 마스크, 저장된 전처리 결과, 데이터 분할·학습 설정 및 검증 평가 기록을 확인했다.','small')
def footer(cv,doc):
 cv.setStrokeColor(colors.HexColor('#d7e0e7'));cv.line(42,38,553,38);cv.setFont('K',8);cv.setFillColor(colors.HexColor('#617385'));cv.drawString(42,25,'AMOS MRI | 데이터셋 및 전처리 요약');cv.drawRightString(553,25,str(doc.page))
SimpleDocTemplate('output/pdf/AMOS_dataset_preprocessing_summary.pdf',pagesize=A4,leftMargin=42,rightMargin=42,topMargin=35,bottomMargin=48,title='AMOS MRI 데이터셋 및 전처리 요약').build(story,onFirstPage=footer,onLaterPages=footer)
print('example slice',z,'labels',np.unique(b[z]).tolist(),'created PDF')
