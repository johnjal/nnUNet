import sys
from pathlib import Path
sys.path.insert(0,str(Path('tmp/pdfs/deps').resolve()))
import numpy as np, nibabel as nib, blosc2, pickle
from PIL import Image,ImageDraw,ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image as RLImage
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
root=Path('/Users/min/Projects/acdc-data'); name='patient002_frame01'; raw=root/'nnUNet_raw/Dataset027_ACDC'; pre=root/'nnUNet_preprocessed/Dataset027_ACDC/nnUNetPlans_3d_fullres'
a=nib.load(raw/'imagesTr'/f'{name}_0000.nii.gz').get_fdata().transpose(2,1,0)
b=nib.load(raw/'labelsTr'/f'{name}.nii.gz').get_fdata().transpose(2,1,0)
c=blosc2.open(str(pre/f'{name}.b2nd'),mode='r')[:][0]
d=blosc2.open(str(pre/f'{name}_seg.b2nd'),mode='r')[:][0]
z=4; nz=int(np.floor((z+.5)*c.shape[0]/a.shape[0]));print('shapes',a.shape,c.shape,'slice',z,nz)
font='/System/Library/Fonts/Supplemental/AppleGothic.ttf'
f=ImageFont.truetype(font,25); sm=ImageFont.truetype(font,21)
fig=Image.new('RGB',(1760,610),'#f1f5f9'); dr=ImageDraw.Draw(fig)
cols={1:(46,139,235),2:(247,164,47),3:(229,73,98)}
smallfont=ImageFont.truetype(font,22)
label_font=ImageFont.truetype(font,24)
def dimension_line(x1,y1,x2,y2,label,vertical=False):
 color='#526f85'
 dr.line((x1,y1,x2,y2),fill=color,width=2)
 if vertical:
  for yy in (y1,y2):dr.line((x1-6,yy,x1+6,yy),fill=color,width=2)
  txt=Image.new('RGBA',(250,40),(0,0,0,0));td=ImageDraw.Draw(txt)
  td.text((125,20),label,font=label_font,fill=color,anchor='mm')
  txt=txt.rotate(90,expand=True)
  fig.paste(txt,(int(x1-43),int((y1+y2)/2-125)),txt)
 else:
  for xx in (x1,x2):dr.line((xx,y1-6,xx,y1+6),fill=color,width=2)
  dr.text(((x1+x2)/2,y1-22),label,font=label_font,fill=color,anchor='mm')
for i,(arr,title,mask,shape) in enumerate([(a[z],'원본 MRI',False,a.shape),(b[z],'원본 정답',True,b.shape),(c[nz],'전처리 MRI',False,c.shape),(d[nz],'전처리 정답',True,d.shape)]):
 if mask:
  rgb=np.zeros((*arr.shape,3),dtype=np.uint8)
  for lab,col in cols.items():rgb[arr==lab]=col
 else:
  lo,hi=np.percentile(arr,[1,99]);g=(np.clip((arr-lo)/(hi-lo),0,1)*255).astype('uint8');rgb=np.repeat(g[:,:,None],3,axis=2)
 # Use the same display scale per voxel for every panel, without per-panel thumbnail scaling.
 scale=1.15
 im=Image.fromarray(rgb).resize((round(arr.shape[1]*scale),round(arr.shape[0]*scale)),Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
 x=i*440+100; y=150
 fig.paste(im,(x,y))
 dr.text((i*440+230,32),title,font=f,fill='#17324d',anchor='mm')
 dimension_line(x,122,x+im.width,122,f'X = {arr.shape[1]} voxels')
 dimension_line(x-16,y,x-16,y+im.height,f'Y = {arr.shape[0]} voxels',True)
 dr.text((i*440+230,480),f'Z = {shape[0]} slices',font=label_font,fill='#17324d',anchor='mm')
 dr.text((i*440+230,516),f'{shape[0]} × {shape[1]} × {shape[2]} (Z × Y × X)',font=smallfont,fill='#17324d',anchor='mm')
for i,(lab,text) in enumerate([(1,'우심실 내강'),(2,'좌심실 심근'),(3,'좌심실 내강')]):
 x=280+i*470;dr.rectangle((x,566,x+20,586),fill=cols[lab]);dr.text((x+30,562),text,font=sm,fill='#17324d')
fig.save('output/pdf/ACDC_preprocessing_example.png')
pdfmetrics.registerFont(TTFont('K',font))
styles={
 'title':ParagraphStyle('title',fontName='K',fontSize=23,leading=31,textColor=colors.HexColor('#12344b'),spaceAfter=12,wordWrap='CJK'),
 'sub':ParagraphStyle('sub',fontName='K',fontSize=10,leading=15,textColor=colors.HexColor('#617385'),spaceAfter=13,wordWrap='CJK'),
 'h':ParagraphStyle('h',fontName='K',fontSize=13,leading=19,textColor=colors.HexColor('#116b78'),spaceBefore=13,spaceAfter=6,wordWrap='CJK'),
 'p':ParagraphStyle('p',fontName='K',fontSize=10,leading=16,spaceAfter=7,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='K',fontSize=8,leading=11.5,spaceAfter=5,wordWrap='CJK',textColor=colors.HexColor('#516173'))}
story=[]
def p(t,s='p'):story.append(Paragraph(t,styles[s]))
def table(rows,widths):
 ts=Table([[Paragraph(v.replace("\n", "<br/>"),styles['small'] if j else styles['p']) for v in row] for j,row in enumerate(rows)],colWidths=widths,hAlign='LEFT')
 ts.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eff2')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#d7e0e7'))]));story.append(ts)
p('ACDC 데이터셋과 실험 구성','title')
p('심장 MRI 분할 실험 | 데이터 범위 · 원본 크기 · 공통 전처리','sub')
p('01  데이터셋 개요와 선정 이유','h')
p('ACDC(Automated Cardiac Diagnosis Challenge)는 심장 단축면 cine MRI를 제공하는 공개 데이터셋이다. 전체 150명은 정상, 심근경색, 확장성 심근병증, 비대성 심근병증, 우심실 이상군으로 구성되며, 각 군은 30명이다. 공식 학습용은 100명, 시험용은 50명이다. [1]')
p('환자별 4D 영상은 3차원 공간에 시간축이 더해진 심장 주기 영상이며, 약 28~40개 시점을 포함한다. 이 중 이완기 말(ED)과 수축기 말(ES)은 별도 3D 영상 및 전문가 정답 마스크로 제공된다. 분할 대상은 우심실 내강(RV), 좌심실 심근(MYO), 좌심실 내강(LVC)의 세 구조이다. [1]')
p('ACDC는 nnU-Net, nn-TransUNet 등 여러 의료영상 분할 논문에서 사용된 공통 벤치마크로, 선행 연구와 비교할 근거가 풍부하다. 다만 논문별 데이터 분할과 평가 방식이 다르므로 보고된 점수를 직접 비교할 때는 조건을 확인해야 한다. [2, 3]')
p('02  우리 실험의 사용 범위와 용량','h')
table([['항목','본 실험 설정'],['사용 데이터','공식 학습용 100명 전원: ED·ES 200개 3D 영상 + 정답 200개'],['학습 / 검증','환자 단위 5-fold 중 fold 0: 80명·160영상 / 20명·40영상'],['제외 데이터','전체 4D cine 영상, 공식 시험용 50명'],['압축 원본 용량','사용한 ED·ES + 정답: 약 115.8 MB\n4D와 보조 파일을 포함한 학습용 100명 전체: 약 1.64 GB']],[108,403])
p('nnU-Net Revisited의 평가 방식을 기준으로, nnU-Net ACDC 변환 코드의 환자 단위 5-fold 분할을 적용했다. 같은 환자의 ED·ES는 같은 집합에 배치했다. 시간 제약으로 전체 5개 fold 중 fold 0만 수행했으므로, 결과는 단일 fold의 검증 성능이며 논문의 5-fold 평균과 구분한다. 논문과 환자별 분할 목록까지 동일한지는 확인하지 않았다. [4, 5]')
p('사용 데이터의 용량이 작아 다운로드·저장·이동 부담이 낮았고, 준비된 데이터를 재사용하며 모델과 증강 조건을 원활하게 비교할 수 있었다. 이는 데이터 관리 측면의 이점이며, 실제 학습 시간은 모델·패치 크기·학습 횟수 등에 따라 달라진다.')
p('03  환자마다 다른 원본 크기','h')
p('실제 원본 200개에서 X는 154~428, Y는 154~512 픽셀, Z는 6~18 슬라이스였다. 예를 들어 patient001은 216 × 256 × 10, patient002는 232 × 256 × 10이다(X × Y × Z). 범위는 축별 집계이며, 최대값들이 한 영상에 동시에 나타난다는 뜻은 아니다. 영상마다 크기와 복셀 간격이 달라, 공통 간격으로 재표본화한 뒤 고정 크기 패치로 학습 입력을 맞췄다. [4]')
story.append(PageBreak())
p('전처리와 실제 데이터 예시','title')
p('nnU-Net v2 · 3d_fullres | 아래 배열 및 패치 크기는 Z × Y × X 순서','sub')
p('04  공통 전처리와 패치 구성','h')
for t in [
'① 형식 및 라벨 정리: 단일 채널 NIfTI(.nii.gz) MRI와 정답 마스크를 대응시켰다. 라벨은 배경 0, RV 1, 심근 2, LVC 3이다.',
'② 빈 바깥 영역 제거: 영상의 0이 아닌 영역을 감싸는 범위로 MRI와 정답을 함께 잘랐다. 정답을 이용해 심장만 잘라내는 방식이 아니며, 원래 위치로 복원할 수 있도록 범위를 기록한다.',
'③ 밝기 정규화: 잘라낸 각 영상 전체의 평균과 표준편차로 Z-score 정규화를 적용했다. 정답 마스크의 클래스 값에는 밝기 정규화를 적용하지 않는다.',
'④ 복셀 간격 통일: MRI와 정답을 5.0 × 1.5625 × 1.5625 mm로 재표본화했다. 영상과 마스크는 각각에 적합한 보간을 적용하며, 마스크는 이산 클래스 값을 유지한다. 간격을 통일해도 환자별 볼륨 크기는 달라질 수 있다.',
'⑤ 고정 크기 패치: 학습 시 20 × 256 × 224 복셀의 패치를 추출하고, 부족한 범위는 패딩한다(배치 4). 전체 볼륨을 같은 크기로 강제 변형하는 것이 아니라, 모델에 들어가는 입력 크기를 맞춘다. 증강은 별도의 학습 단계이며 비교 조건에 따라 적용 여부가 달라진다.'
]:p(t)
p('05  실제 예시: patient002의 ED 영상','h')
story.append(RLImage('output/pdf/ACDC_preprocessing_example.png',width=511,height=177.10))
p('원본: 10 × 256 × 232, 간격 10 × 1.3672 × 1.3672 mm → 전처리: 20 × 224 × 202, 간격 5 × 1.5625 × 1.5625 mm. 이 볼륨은 학습 입력 20 × 256 × 224에 맞춰 패딩할 수 있다.','small')
p('로컬 원본과 저장된 전처리 배열을 직접 읽은 예시다. 원본 z=4와 이에 대응하는 전처리 z=9를 표시했다(0부터 시작). MRI는 각각 1~99백분위 밝기 범위로 표시했다. 네 패널은 복셀당 동일한 표시 배율을 사용하며, 위쪽은 X, 왼쪽은 Y 길이(복셀 수), 아래쪽은 Z 슬라이스 수와 전체 3D 크기다. 복셀 간격이 달라 물리적 길이(mm)의 동일 배율 비교는 아니다. 정답은 예측 결과가 아니며, 전처리의 음수 무효 영역은 검정색으로 표시했다.','small')
story.append(PageBreak())
p('데이터 구성과 정답 라벨','title')
p('전체 환자 구성에서 실험 입력과 정답까지 이어지는 통합 도식','sub')
exec(Path('tmp/pdfs/add_overview.py').read_text())
story.append(RLImage('output/pdf/ACDC_dataset_labels_overview.png',width=511,height=480))
p('분할 기준은 nnU-Net Revisited의 5-fold 평가 방식이며, 시간 제약으로 fold 0만 수행했다. 논문의 환자별 분할 목록과 완전히 동일함을 확인한 것은 아니다. [4, 5]','small')
p('진단군의 RV는 우심실 이상 환자군을, 분할 라벨의 RV는 영상 속 우심실 내강을 의미한다. 각 진단군에 속한 환자의 영상에서도 동일한 4종 분할 라벨을 사용한다. 학습·검증별 진단군 비율을 도식에서 가정하지 않았으며, 라벨 카드의 크기는 실제 복셀 비율을 나타내지 않는다. [1, 4]','small')
p('출처 및 확인 자료','h')
p('[1] ACDC 공식 데이터 설명; Bernard et al., IEEE TMI, 2018. <link href="https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html" color="#116b78">공식 사이트</link><br/>[2] Isensee et al. nnU-Net, Nature Methods, 2021. <link href="https://doi.org/10.1038/s41592-020-01008-z" color="#116b78">논문</link><br/>[3] nn-TransUNet: An Automatic Deep Learning Pipeline for Heart MRI Segmentation, 2022. <link href="https://pmc.ncbi.nlm.nih.gov/articles/PMC9604839/" color="#116b78">논문</link><br/>[4] 로컬 확인: experiments/acdc/README.md; Dataset027_ACDC의 nnUNetPlans.json, splits_final.json, 원본 NIfTI 및 전처리 b2nd/pkl 파일. 용량은 공식 파일 메타데이터 합계이며 전처리 결과·체크포인트를 제외한다.<br/>[5] Isensee et al. nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation, 2024, §3.2. <link href="https://arxiv.org/html/2404.09556v2" color="#116b78">논문</link>','small')
def footer(c,d):
 c.setStrokeColor(colors.HexColor('#d7e0e7'));c.line(42,38,553,38);c.setFont('K',8);c.setFillColor(colors.HexColor('#617385'));c.drawString(42,25,'ACDC | 데이터셋 및 전처리 요약');c.drawRightString(553,25,str(d.page))
out='output/pdf/ACDC_dataset_preprocessing_summary.pdf'
SimpleDocTemplate(out,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=35,bottomMargin=48,title='ACDC 데이터셋 및 전처리 요약',author='').build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
