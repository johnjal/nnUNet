from PIL import Image, ImageDraw, ImageFont
import numpy as np
W,H=1533,1440
im=Image.new('RGB',(W,H),'white'); g=ImageDraw.Draw(im)
fp='/System/Library/Fonts/Supplemental/AppleGothic.ttf'
font=lambda size:ImageFont.truetype(fp,size)
navy='#12344b'; teal='#116b78'; muted='#617385'
def text(x,y,s,size=27,fill=navy,anchor='mm'):g.text((x,y),s,font=font(size),fill=fill,anchor=anchor)
def box(x,y,w,h,lines,bg='#edf4f6',edge='#ccdde3'):
 g.rounded_rectangle((x,y,x+w,y+h),radius=15,fill=bg,outline=edge,width=2)
 for i,l in enumerate(lines):text(x+w/2,y+h/2+(i-(len(lines)-1)/2)*35,l,27)
def arrow(x1,y1,x2,y2):
 g.line((x1,y1,x2,y2),fill='#91a8b4',width=4)
 if y2>y1:g.polygon([(x2,y2),(x2-9,y2-14),(x2+9,y2-14)],fill='#91a8b4')
 else:g.polygon([(x2,y2),(x2-14,y2-9),(x2-14,y2+9)],fill='#91a8b4')
text(12,20,'A. 환자 구성 → 사용 영상 → 학습·검증 분할',32,teal,'lm')
groups=[('NOR','정상'),('MINF','심근경색'),('DCM','확장성 심근병증'),('HCM','비대성 심근병증'),('RV','우심실 이상')]
for i,(ab,ko) in enumerate(groups):box(8+i*306,56,292,116,[ab+' · 30명',ko])
text(766,203,'전체 150명 · 환자 수준의 5개 진단군',29)
arrow(766,224,766,251)
box(8,259,985,94,['공식 학습용 100명 · 본 실험에 사용'],bg='#def0ed')
box(1021,259,504,94,['공식 시험용 50명','본 실험에서 제외'],bg='#f2f3f5')
arrow(500,353,500,392)
box(8,400,985,115,['ED 100개 + ES 100개 = 3D MRI 200개','각 영상과 동일한 크기의 정답 마스크 200개'],bg='#def0ed')
box(1021,400,504,115,['전체 4D cine 영상','시간축 포함 · 본 실험 미사용'],bg='#f2f3f5')
arrow(500,515,500,555)
box(8,563,596,100,['fold 0 학습','80명 · ED/ES 160영상'],bg='#e6effb')
box(632,563,361,100,['fold 0 검증','20명 · 40영상'],bg='#fff2dd')
text(766,701,'5-fold 구성 · 시간 제약으로 fold 0만 수행 (동일 환자 ED·ES 묶음)',26,muted)
g.line((10,745,1523,745),fill='#d7e0e7',width=2)
text(12,785,'B. 각 정답 마스크의 복셀 값: 배경 + 심장 구조 3종',32,teal,'lm')
label_colors={0:(70,83,96),1:(46,139,235),2:(247,164,47),3:(229,73,98)}
labels=[('배경','Background','분할 대상 외 모든 영역'),('우심실 내강','RV','우심실 내부 혈액 공간'),('좌심실 심근','MYO / 코드: MLV','좌심실의 근육 벽'),('좌심실 내강','LVC','좌심실 내부 혈액 공간')]
for i,(ko,en,desc) in enumerate(labels):
 x=8+383*i
 g.rounded_rectangle((x,827,x+367,1261),radius=16,fill='#f4f7fa',outline='#d7e0e7',width=2)
 g.rounded_rectangle((x+16,845,x+351,904),radius=9,fill=label_colors[i]);text(x+183,875,'라벨 '+str(i),29,'white')
 text(x+183,943,ko,30);text(x+183,980,en,23,muted)
 # Each binary silhouette is extracted from the same actual ground-truth slice.
 mask=np.zeros((*b[z].shape,3),dtype=np.uint8)
 mask[b[z]==i]=label_colors[i]
 mi=Image.fromarray(mask);mi.thumbnail((200,200),Image.Resampling.NEAREST)
 im.paste(mi,(int(x+183-mi.width/2),1011))
 text(x+183,1234,desc,23)
text(766,1305,'환자 진단군 5종과 영상 분할 라벨 4종은 서로 다른 분류이다.',28,teal)
text(766,1351,'아래 색상은 시각화용이며, 실제 마스크에는 정수 0·1·2·3이 저장된다.',24,muted)
text(766,1390,'라벨별 예시는 patient002 ED의 동일 슬라이스에서 추출했다.',24,muted)
im.save('output/pdf/ACDC_dataset_labels_overview.png')
