"""Eight-GPU MiniMax-H3 final launcher for ljy060802. The verified overlay runs from node-local scratch."""
import base64
import hashlib
import io
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
import zipfile


ACCOUNT = 'ljy060802'
ARCHIVE_SHA = 'ba34a095c732178027bf0650b45534afc87c704c0b587078eb9b100387bdac86'
MEMBERS = {
    "run_final_profile.py": "d289114e4424b3b99c0f04d5ede0ac7a3db4cd5e0459c90db13185044f431200",
    "install_final_shape.py": "18e5b136a41b7feaa66cdd4997b9e97e98ec1280cabea4a32f2a75acbebe9f64",
    "libh3_final_qkv.so": "9fb056c250052ee9271e1d9df70e3fe0a1081daea0ad97260b7f9c464da15f10",
    "final_visual_norm.py": "e8fe76451ffb3a399c2a586065bf70c1618b297dee38715f35f2fc19dd609984",
    "libh3_final_norm.so": "edad275bd866b417e30f336c081f5db4d460ebfa098bb9a918129c7b6eea0ce5"
}
ARCHIVE = (
    b'P)h>@6aWAK2mk;8fn5~gk2`V|005jj000yK0044zZeM0;ZeeU+aB^>EX>4UKaCxm;>vP*UlK<|%f`hxNkPb!bE!lUhJ#WUDaaBA?#mQ7'
    b'{$yydgLK4Rm$>qbg#^e9}x*GrqO0tq{Z9XIv9*st$`_~U3jIpa|wJtk>pNGaxltefFQ|H%#v5XQwHnKcjMlpAc&sAbPM&&xKN+Zq6C`}'
    b'4undXLXEOTD0jl?gb2W}gmwqMdbSQ~y48n?ICH%5?dGCz-sG;tVXC($NL^V0D16|@%oWSOTM7?YIzsf?qAA^WeMqVl%%gL_+bZv4bw@m'
    b'vvD`^6f@tDoW@XmF}BidE|$u&Vmr_~lxCr-fKIgEno^Puh^2tFL0MlPszQ$RyxJQMYXC&ysI46j%K_+Q=Q2+l&`#otreQV*Ul1L}!&mW'
    b'yy=u*`&d}8U(xr>ywj{U#~u287}c=dLB~uJj(%@r||<ft&?|`x7g3<yx7V0&E+rjJLrxE;m{AJoG&K9vd_=Q!DKR8jKl6^;18Fh9v>}&'
    b'@z7t6{ptB|yx`;UFqlrpL4PtC_9yJ*%hl!0Es%OXG2jooO3FOVqJUi(CR-0W>+LE{I<#yj<UzN`Y=cpww~YG_zL!@C3c$&>yFGqU@Un3'
    b'Jj521~f_nVNwma@lyL}=bR?(t@zdAI&A+OrKEXsHsC5m|69wkej^CaMk_{+(=k0e00=uNr<|GeLuaPIe}qd|8VPWsF4G8|94QxHUN5O&'
    b'9lad$i&1&c*L9FM#G>7W-5gW<>@_Swm&%YS_Mc=<CD8}@pm5$BWfdC>1pry#Tbq8Ie1)9&zm)SC>)Ly&g3oc5Rgz#omL=Zn!`H0e&y{c'
    b'hOz1I|u9Uw!&;`46Nu822XUd@vpigJ9v0`@BCI52k~`xZhv+L3cQwP8R+!n2aYOUrx`v-NC547!Ak$u(zD}VZcC3phwxNX<d*=b6!??V'
    b'uVppnx$XdyNra%?7%O$i)v$oMTh0uos6fpvE~Q^?s*@+i;`!BJL=kC-2R3aZm&OtZ)k&miMakJta2X#!7Dh}YDlBcaDrcjQR?OVUsaUz'
    b'(EXBE01yR-&tcz2b~jn+vP&aOSH{wh<HGQZnDdP7uMus)_`PE7gKS*VaobpBRpG`_QJT4*thhO~EK7<42AXKxZBa<fa0D3|0EXm;-eL>'
    b'pXIhrC=1*a?0#h^<CG0;y3X#Q$Q$H*YkWozdV4&D*!>l09LrDTr0?wW0A*6amwOmF|CUeRS=xja4dCa4dOR6TV7*?CCFa<T+h?0;er3<'
    b'p;Nm1n->?(*N_q`t%AZQS1`sgKoA{wl>>@H!J1ICet9J#F5$$1uoPKs?x=5cSHUrPQH&;rSQk?{byZv(D_tsa7zK&UtkNF_|1Xd8ks&f'
    b'XC8?avqOf&$Vq@h_`hkVMUMhd;qGVyr3tvGh|BO>zez&o~Mwh(LV)vcOaLR|RLwn}hH-1@JPfJLX2TY=#*e<YvrDa&)C_hPG#W7Kq&-X'
    b'msFoHgMiJ2NyUCEhj3xFv?A9P76Rs%oCH=v5cQwqjynjcJ4<&{IkHwt2|G0lil)|2c^;J;0!|nt^updrWz#$OX~<sCJ0g>@&>$1Qj~D$'
    b'!1n?yyjCQCW5XVa2WkQSV39Q6f<VOTpeqE(FpM@f!@*()`y*(hio{vd-)a`4l?>1t<v@}GAu{lf?P4S~OL*NC(eHj-DFI#ATYUea|NAA'
    b'x202GcnZHF1AqzKxHNrv2TB;%BptQPX8yp!b-Jd-1kQR6hxl^e`<la0okge3Xf>1F)^_F_{U&d!%`k)rT8tNdAZD1-|k!u7C&9@W|)e5'
    b'-<5CoI7jbA=}1#Wq858pts@?%MF!^6mj323T0O-=zKf(Rlq5l{IbX2<xL#9Pn;uAm?2q5=VDQV4}Z1kwKB=p_GVOzg+Ysw~^02h|UXY!'
    b'#0~IH+T%@ipO3V4P?v4?K^S5qtpQ5_EH8h&ALP6nUT!kB|}rI+KtnN>(nb%H>p!lzgLA)+?KDf^`}}%;lOaOG9QeP<#+T6hOoSCk6-QS'
    b'24H}t@#a{QZwxt-Q7?5i>-}TZEq}FTPdsZEG-bBG-^i1bKH~<fdy=A1<_XlLS`s4h-3?gTxx55fgLQ%AxznTB7hF8swm{fXfl2pOozZ='
    b'<K*;JwP;*~;6l^EM?ZmYW^HblvA-&ex2|E%Sf>;7l^<+78@>S>>?kD#adn*`n}3VhyX1|=k#X>kwhA6$2VF4Iw|jQq9>7=A4L-R*nekk'
    b'W8rma!Y){zS()Ye>HgRkZ#<Ti{BbzHJ2#`W7TyXfCaHs@}iE0CA^cVFz4;(^EQw-n5<il$IsjbpRkybhAL70M?CMjhWkno@xieOk7BiL'
    b'{$wYsqZWI_4c7SB8WvB?ok!YB=gm_F1|IRVlxbF*=^=qpV`3ycY2S-bAG8TNtY)Fd!SgtS7Zt9IcUvA<b_zJY3U(FB>V`rTk1#i0qB_8'
    b'{Sr61^N<hfMmM%Y0RB02n_}kEA7rIerKTE&EM|XbOkl*uTg#G3L*?4E6DcKt;gsBec*3Xtc=HS+xRTq=I@wYa&d7#+Eq;>cm70|3dD|t'
    b'VUZ7Ekf}QCVTFu`XCN6(`a_HH#Ac;)<OU1KAMag(w(d-fzt#H+hwP0cWp@33qoF^L;oP9LY$90L(*!u?dx!&qZ}UnsGXib^ljk~o<r2Z'
    b'^U~~+dg-&|7QpOOD<~5HoIF9zFjdA~L>SKk2Qdd-tNWEJ1r`N!j&d?y5#&);)*~tECKu=hab#j}i?MNuu@0Uk{&=vB)6@G$6oS>ZeBe|'
    b'#Yv2+`pJA2@D3|jMKf6vqJkf`nGyddnGW4Q=>X4N@dFuhX(2M<)Mfg)9NkFr^LFez_fV_7fuJ`922BLQ&uxSJWb2Wfbf8-{_zj)^Gfj('
    b'cX&dx+TYU;ni^X<p4pWj{G&RBc<^Y7h*7BdJ%sFygf8woFJzu!L4CRjPBD2S1@deB&$B{BdSufWtcM1EXrE<jADqo{Rc_{gYL!U_$gD6'
    b'_Q%7$D)p&<%vg7EOlDgA;~eRqMu$iC)Tjce~D*h)~a#QC^fDW#~?pteCa8G5{9fgH8Zin%tyqmkL6glT<Z5Kw6Lyjo!nadN73+U@Z{hQ'
    b'ZOPWcOWNV1P$W1Wz(i5ayPxuWX+}DiWO^niyaF_DHd*KU|z%#{Aeb4sE3HxsSjj?QqwU1uFH1L7miQ_vD(inlQCh6TZ>*AlLa|~QKBkR'
    b'k<LjMf52!HAkk)stIXa(7pYwv$Pr8`<iTVr6a3#!aZ^+rgi18&hDz*mDux2wKFEW4h%gLwe@hdUol`wgQV`iRBxV}Iw%SiL^xgPb#zPM'
    b'aI1!?}y=VHAE_zBQfFppS7FO3O;_f<TZHCfts1zi<Pnwpt@tEfKs>mtG%$SmcheIG}wA<Y{g-MkGJkW$)bLmLInMk3*hTW~cGOWGB)*!'
    b'n#ZpO(DEIp>M2RsZt=By8I$Jw-J)uY<$?BlQOwpB9c)>@*ghO7UucD<ZX8zU0oD>A%~-eSxSH}zUrlvc)2Pu)g54&{OB+Y^e303L5!;W'
    b'!SJRM6Lu5?~|-OyM`VC<o}|Wr21|Rc8Xd4xLShS>FoXHE$!-iK<ctcms;r>w<+Irc=4!$v0^5Ci0<5Vo~yt-c#KP^k38yYJmu6By;~|8'
    b'i#1Cr%k266~UbbP_Ahyo2B8-=AJ4?$}K&hTVmO^T&KxEfFw$t05nPx4!}vA5F^;D!Y=wDe28pDXM>+&A<I@w2}eKz1_8NrT><_8<ew%{'
    b'AX!0<V=e|XmmdyTnK?T}KJ8O5C==-0&E~AR9Xy7vj+v_VgaAQBTe<C3oGwiCwr^R7y+v-}<CHbgW6gjg!U3#_H0K_tD<Ft;XWjW3TXB#'
    b'K9kK&GOjY2p-*Vla$jVzLitvjprK{IV6E;V6f&g1)Zp@l>27O4$FDR=<9<WA(G@`;2`H?IDuqKQJWJYXs3hw8@+RT~xw~Jq|KmGOY>(7'
    b'^#K^JRFLnOX`L05_QXm^hFH~0>!(8te@RrzswLqkZz|5`^GeP|sAs^|J%5mTJ&Uw-@e`3j|OX~A>pM;K%;*)tx)3uKTHp8NBm6L|R_tm'
    b'GTdxOcEwahNYmH*eVRA^X(WH^rLPv7)FxL_f`++}@FJV9Bl%#kL{00|-#X<(|=l;BBcwG9L=)ocz#)E(n~f#KGb_t9gJC&Wfw-l;UKHq'
    b'CgIHmn_SQUaH;dy)ugyy*u|dhmq{(Xh}g+DUnB|=UDpigL{a&FnJYQY&bm<+=+e67(pqUBO_{5$i9WE@0vI(j6y<eOpl5+(?f6(yrX!Z'
    b'nZyn65xs)EC}J18h|`f^^rBxiv`Y@6G^!sEwdhAA3QDfnA4K|;@v^zBib#Lp0#lt1U4XF*2DVJqD{%`34OnZ#2E49<pTj==N~%pqT!}$'
    b'juRjz+@U{$okGcm;5BjP6b)kx6wkm_+RN>8tBD+wy{k;LcB#%Z7lQZ0`xKm?uy9xe@EXheUIGb$9EFoY4o}zaLIjtW-L+L0$-vz>fE`$'
    b'^{uz%har>Ip`$?u%?z|+ctcg5S;UFgi;8ijFZns?z_%LwomklDb14P<Tv;q{|B%iTDV)v1iRr^~7$&7|SYgr0bH`&<P;7>ug8WBmxLp!'
    b'h>cyD36Y-(uMtdubkGG*gI`+BcADAVNH#X8<<9<-i$REuYQ@V>UmX?$Rce1rJ87i+fsZ_LHqiU9xO>kFeK_7hQM__yk>Vd-I>%2P$UW+'
    b'Ybl_O4-#-m9@JpMF*~{)zV-Avo6CjBtnbOzQhUBPKM{OCn+<MYa=#nmQ6xY_9cni5<~83$E3XQNvw+^oG?tANrSYRG&}eJV-s?gtB7mn'
    b'LX>6L{D0l<?s~FHy9VzZ#A(6h;%xWk8VpC?UHgl|E7RERI^Aw>Pi$Bt*)u6oE&)9gjq<V@Qk0`^>OB>5q=$O<;aXe@!5ZT7Cxk#e<f*X'
    b')A6Q?rh`UvF!H3ritHOQ8X!&9pr#@t&Jh1AbrVYP@Z`iR*b9VO#=4XK+n!*w-qkv%JuK4S}EzJmDPIlm&o)l0<t#0HG?b{|HyYx3qDLp'
    b'c7Hv%;#MFMTNY{`B7bU^+-9Ksy(A?|A~L`Ch8$W(p|*&fIa(80uQ89eb9adQvsBMh=%2j2VZ-!4CRzhB>eg?}JKx-po{QXi>Iq+R>t>y'
    b'sJX?)oe1VlL#3jVNo31dA+=N^Fo<#PnQ6%Vuz1jbEstlBt~(>9P2MBnLn82+PEvRAT4G2Y<`+-|+q-j0!4P>^tdaCKqQH^jP3U54Vs9a'
    b'Z^H23cuj!L>wdVnmT8*-u!elB{6uUZxRyc$HJPMs3_pT4YKkMOu4s>(X>+lV9D#RZ|y?vK(Zwd9q%{5<(NBJ8pR?ae>+r2@g8}+Y~E>z'
    b'T1u68%}v>Xl8PUq;5?c7Wj;Q2@rr7*@$;>^PvNl)Sel_GCLyw<krob59-=%=X6*X?<=?%__qX1!A8)PzJnB0caVJ{ee`t_BSCJk7`630'
    b'>l<yX>Nh+ACE_m`LnDTdedx8jIGL^22D*&+Ij9yk*?b(zji3{{LMZ3A8k{ygxUU7@+AhyuXzogh-VM-8`_M5=bH!R5tM#GOrNn=LL6}+'
    b'^Mc!v?dFD~lCBIKtqT7;CcpHc@`yr!Zs!<7Xp&|dvXl?+zhI%uT?-6ch&Ga~gn0B=;)R(OgIMr8Z=l!Klos4jdwAzJ052h|~;PtYo{tE'
    b'K)27Hf`ATd;kmR;zf`$jfdE(ry1dw3s|Wac!zEs2!SiMA}kdeBjt#Y`?@3ZCSW8S@5H$Rr1hmaX6M%OF>h4e%UV#Qnj~!T53`qx4_Rf#'
    b'EN20^PI*NgTP2j5RNR_ntOHHrcB!c7qKgA_htimR_0t=&D^b5Z4F<x(>$`J{hFPs>!35ka?}0*jJ<>`8-(uJ1MBeZP3$iSx#Y@km#iaa'
    b'cb?_P3p;%8Be$mla#zqgIQG@E+^b&bN4dW>QF8-7K;={_)k(%}Wqou^bh-kr(b$Qxx+LbdZ#nmj^a(E&^b!WD5QVv~v!;Zhw3y8utUxE'
    b'BNoYb0xPlFdERZpJX}Xb_7TGd=S(f$cD&H+e>DeVWuG`mY2;e~!WMe@~*W=gsS9|tj%k3?2oSrZ^5v*HBN4Cn|n93a;y<^($4;nT-VLf'
    b'QjuO0e#8hA^|0RN6lN3SXm`t0P0Y|1EkMI_Ck9KM#{KjKGE77T>3{ZP%oI9xP12s^Y$b0dPT-;bj|!Q<sAy}dFeFR#-87=ZLnMT+wly;'
    b'dslowp`?w53yvF)XFvgcdoJZ0y9ACr8*-g-IkO%i}qZg$9)=rks}J7haYY(UW<ElD-dl7e+Mo_Jc-wpgz7wT$BbpQK<IncPzv+WuG;Kw'
    b'wGuE)^DsLefUgHZG>^u)nKf^=K3Vy_T)c<$92u<6{G)d>|KC?-0xn;>7o0+`R%w;S3UoMu=C{K;zN2$uW^%gb@-^G)ZQH(xnj`4r@87<'
    b'N2>H}Zr3eZ9%H@6Y%!}@oV%~+f|64^1B3DH2E~e92k6$Tq_p=3nr*s2Xqg8O5bq_}i55~^(LWfxVL<T|=#K{|8L6_+hm2Ngq^Jj}0Ab0'
    b'V@!gjR^DM`s^vUyHE{tbrcwsx&D~GRRUsatf$BIo;9Qk~8`}M;YX1D%70uHzL{}X~`FXO6M%j<rTn$sf)^)k?X?MWcSxAbBMot)=|X`o'
    b'&wW;>7J)cczQulmGOA6LxSRQS9)-g+Ps;0e!dm8Vr^>SOn4%SS9}5^tHUe6D!hP{N+r(aFs-mv7A9-;)m12PfKV9%tC%=cRnavgY79A9'
    b'*g{&eqSXKsR4sNI0jCbWX>XssOTajaG?CJb0yg!Cs+;)mPaCoPqZAu)dw5CquQAJd_fJou+uEtUD_Vw6XDEp+;<ti;7ZPctme^n+Cu=E'
    b'Jf>;sS;HEU&j>V%fkI;d8Yo4co3t5^Uxl)fY@J|{_*RVPhY=yKVN@7N`SB!Gk;qq`tIKUXd#i{xTZ?fxN;?68G+Jn#htX~iC;MdF^)V^'
    b'^GphPaqxfk#0?xG8{#<>xYFh{)Z-NK*a^Dy|FPIO2%uLb8K&ZLi^}&{?Ua50nHAOym_2K~dpK2ZQs+DQY^xerziF*X@ql7a+3Z7_2IvK'
    b'{QrHUa+Vc>}JWsl8d^rir<AaD<@1j3<-C6xmL#u#_$I<o3{zd)hO^^8nMxOjXP)h>@6aWAK2mk;8fnAXWIuV2s004(B000&M003!jb97'
    b';BY+q(+ZeeU+b7*03WiD`ey;@sy+d7hd_piWUX3Atj(~@JympzQjv6T~79NWj2oSBg{EJ}nVjwzBMDcRa6?>pCh%MZ*i+3p6wizGXqeH'
    b'd3NB8f%==o`LnfOCEtWw{rI%!_<B6=^V-vB=AVsbKHUwmu!PL7cLDB-rljJ=UAC{jEJV2qG_JL6l5#7Dr43!%@!O{@QFb8m#Z7er9vd*'
    b'Me~pr#TyW*(eNp`t>ha9O>t=myh&woUIMgc+3*`2INeAzO0a>LO*4rNgjm7+f4P%XNkyk&ujP%#kn^YS>pADq?klOo{KEE$8rBoQ^Jt_'
    b'(c0SD`_@&9IW(l<x`QATu4~$<$l`D+4AV}$R7CmO$@K+L@%=%svGcmWwbN+qYzeWywc8X;f8QVMHpHueXn4)WUeou4*YN!P-L2P+-tJ('
    b'(zx{gK_nJF{W`nQYoSwC=fmQoem%U)y>?Lb&(bL+`t&5MXo2x%!<JRuZZo^_*ueZ1NEVkX;w%Be1o?dNl@4{zjecfGiK}%yVbo-#m40<'
    b'(SIldTx$UaYkR2cD{#qLKl^I(m^Uoc=%3?jdiulSdGK_=KIFPw;0n#QSt)QU-eB>H#4cZDD12I|LRap+qt68DN>miA##Yyxq4zMG4O+z'
    b'?Se_Je5X@JT+{<0et+3E}ueA7pMe8;3!3XP9Jzz{~E(lPEV}5R*9$Yg%l;ZzJ)Lh<+}7X?`2o$V&vv;z`;UV2kVvviqurnIyi4qz<u5M'
    b'G}Gu7{#oKrXP<J(6OOtEtcgeEzh(V7Z0MZc+oWP(;ydaZwAJrJJ_^9VW{P4X??yIkvkOeSmfzU3PGe68^cfNlFwvHYGjeNJ9_1&0@fr_'
    b'P#?%zo8?vOm)q9$jn<fYwTB`HNd*}@k0Vi0pvWg_M6bg%z?D}=Z1Z634TXzMZa%u_T|1A%AOluXE%AM}+y#H#z|Vj>nv6xLh?C$!kd+a'
    b'GdLL?Yr)Wpmjg(Z^yd26wBPM+-3E5-sL9X8oMa14Xa!yDg*8{H5220pMC)n$Di-qGKQt4Td%j|)dG<ROT?t&^$g26zb=dxcwH7aar1u='
    b'+jL6l7fgP<QE&4*8nW}%gz24IQ&{VVs~>G{!_`^&Gbb8b--v;E09$qYZ}=LSyE!T&5Z4@dr3ERXL*lsUK<3phh43i6q=a?vIj-XNT0Bj'
    b'+Za2yIW`bfr1{XY418dl27iF@+jFgU;m)>?F>DJcuJS52@vLL+T`qp#u;apCO>_nrw5E?Nx28{n^q?rhzYFFdYz~$h3(St=_~B9&g1Ev'
    b')o97s~?D@d)<|$r^D+)Tmjucm{Z#x4RgT0U>_Y->QVM3L?$iVh4|~R?fp`;i#Bv}db7fWaG=6WfQwV(`G{=@G$Z#O<NzHZctN1SU>Eeg'
    b'LKdoVh0SCj{wQ~I+~|g>myB4k(L%hODYi1e=MeEgd0;$V4q>twgjc%5qR^&HEfm>FSsFST27NW1MZ*K(r?$JWp2wC#eS5fTV}Qp|+Rbj'
    b'=3MD5DgKhZ%VGNMM>R_)(y=W*5*j2&n49(S&EX{Ii!!({Gz(P^9ssDlG@={WFE9=N6VGh(a=`F2+c$!5oHBTF?Swz0^94SZ+C}1_DmN3'
    b'K{p}y&mOQKa{6p)}Fr#`8z;GJ2jA3Tf*&Y`gVd{hDkqyC-!20R?FpoO^5Tp32<`$#GPg$#ymk`Ca3G$4no`={#RFhWLPTovb3m=vcCAr'
    b'ZFfpf|w)^hlg04lBHjhH&VAtFncV{knM!NZ4r?MvmsKT2NZRuAvqommp==UG1BJ#MMTg3W27T!T&D^2TXt$IC&gpBAwE*oOd4RP77N(;'
    b'UseV$wXO0%Djxh>k|~<(V>806s3M$>;bla=Msbp{+np^bGnkU!W7?$MlMOML?dSW2!fzz)l>n`)bBpXM-pw@QW+UwsA-VKk;P8m9ldpr'
    b'-d(%zAvQY*#Wep-#+58Lyet!W23V^KT%$W%wY$AoO+*VE)FT`|0(*&5&{YU3tcb>`JX<wDQU3!nB(+LWImMGD;jx5<$^ay4?B4<60_os'
    b'<a1mfr5N^R_Hz@7`4A=lW@xTo>rp?V{mXG3SGl+n55RSPDS|O_5DYyZfF?0w(Hn13?8Hq3<8bu5w7~W}uF2zJUneip?ExSS70oi1@b@F'
    b'$V)fK?V3lYlCv>gjyd78|<0HP-|Op%IA$x<v;_=iNRK5t0sHeDCLyKXTf(8`d8bqIY|b&eKTD$f0UH^p8RlhTeaFfa2fg6_xRWE^ckj|'
    b'~hTX)p$H%kdy`Bx>I%IzkUAtX}A4#mpe&RXwycIP^8>zFzThSF=^N=cQxwpcAdcj~_m{Z;y^Yw9ZdJ)PUK7zAJGDuLY4#v`!;pOfSdo!'
    b'8}1V4x?063boKRN+^qYB@|0-s{|bP$E}^$hU6jhG?~wsracl5elQf64`BR-6t@PPWx@}0XP)mRxk!1rgDu*F<Zo5wtA>mq7dIE>Xskb$'
    b'_IIK(79}$+km}zvbg<lMuud6665v*ioNcr;9N+k|5OyfQk}(ywVg4rlYCg%f%@=3HyK+u2B}<CJS*S5!V02MD#wv}Pmfi(jC4T1%Xy~z'
    b'-tpCXFGGG=^^zvP-A}m>+S@V@z?u%MmN_<J3)gl3UIU&*1&>n88cNDSaY^uItFb;CuNNDQiuF%H$e>!T>ZVuDGIeyQ(MD|iL<4wNks1g'
    b'P7Ep9&T#%fFe@$1r47ly?|&;5Ax2lx2s_<hSggR~Ea=FP^|HkU&8qW&nx$jcY{uS0(T`R>)x`3EWg(?7M=Y3AS(7)--;{+QGxSN#hs<('
    b'-JbkDTxiR`pwUB{APL@Th861XuxKIA!->g8*sK+W!kncR55@#B2~$G-AFdoCleADk^NjqKD8JN8ya!j}U}KLLfP&-Z+p<RumV6q~6d2k'
    b'kpGO5t8Mx0_*@(?J_fp0YS}{_O24pP>Rx@6;Zh+_H_+Sb1%C?K*|T<*3{!gszHl&MdbBh`!dYZRq7QjnnWph&6c=21=p3qq;$9n-d5u#'
    b'K_Ws(%ME<6sN4jLj}T+~Vv2dIMPs1Hfqv!i%9+BTCX_Ll29^p&uL?=jrJ(<ck_|LS#OxLcdty{7I!YKdLBOah%ul&T5$B2ovVt&l*sj&'
    b'S>iz0vu}p-6g_@X(I(4Ti)|A;(h*(&6Gfe*fnEI2`u9jHJE~^SJIy4Hkd#zHDJN1OC{d`$p247`E|9)N$QDMOxS28XW;ivObodrLWZ7?'
    b'V}>r&D)d)6m~hVbmXpRd?zWY<#pKalP!?bilhUd4*PA4qy(InvmFu&8CbS1B@P(1QsC7GcXThRi|bH%vt3Q`Y4_mQHn3d6sah)q-b<ra'
    b'J#hp@H=L!)gPs*DWwdtfk4-7mEstPFc&Nf!qYkpka_WvWBoUVZc-xMY$3YJ5)Sb2_pyxt2hb^&>f28&%V66ct_X-Hu<YR>ePSirFSCDj'
    b'4&Qz_p#3G6HEbNVc?7W&zwMvEwVm{+aN0Z!kJ;eG=Imdf@o6}BaA&C1Sz$j$qIxGQ}MCNpje}I4N<)IN3#pFagWa~jz7?V#^FK7e|caY'
    b'cKk0}Uk~VizUG4PT2~YuY<(aihvt8V9`NrBh7F>jw5ucrSP76H5BcVoX$+fKhK&ehvw2IM_%JH$LXSywmzf7`)_q|fsugj3GY&6*O8WV'
    b'mW}`80H#YXWUz*m|SM&Fsd7FLz_P^i1{p<U;e}4b=kMH09{{7qEzJL4c_iz96Tcmr56taKx29{%P;v>~<=(RG)%T60btR#Sv{RvjH@M+'
    b'#TG%d;TpmR6}7WiNzt3wkWgM2faXPZH8cDkB3Qam(!o%WG=XdF853UCkpmp~gH0Q$`lKF%wkdrsy!|8#nN3q<D^S0Bx}W_WyYcKh)hdq'
    b'Ri#+q0wV`Snff^4gr=wEh4nvIU%5SM!e-C%0!uH>Vfp?j<n2o*!S{x+ksUixX%>xCsodZ;pOGJ^#62{qgAXvUTEKU))|Dx8{ULY4O+d8'
    b'a6fOh_a#o&sRs6@9}}aHcVJf`|_%Fd34n}G3W1K=CFXP*6nr6G+8lFr#*Vru?xV~>9Woj)8v*iWBcRn8L)zNSZmr#B0`MdMsAYEL+DBl'
    b'qg;h^ehtAQXC9`>6M#_!phAJQ!2Gj62BrWkQ!+j}`yC-9eZbA!8%A-K2Ym@}1<Sy<7$Pw`mX@J<06P!v(SRq$3sqkq!U3M!<QSzPob)j'
    b'RhJ70oDxz)Qb)^&Dp%WTBf&_{aJwAY4>zqgfNo-<2Ijn)m6xp*k>LZ;#<;H-20asuzWaFl6Jg^&sube8aY8D5zXr_XLoKmB^_Q-dYK~&'
    b'?3bb33R^b9Qp3LM2jDet5mS{3|nR=?_R<>8df<XnmlD&p0nw9I&wd=Uj&c+gmlkPD}4I{VC@AjBh-`mrK%ZgV_>!#r)_u#mD8Ng>bW6b'
    b'&5|(mCPMaiXM_r+1QCA6Uv3eUt}nZyb3d&wqvFZ>TdNkb+M~WMHBTbM>({=CJbEr`W{g$<Ow_xybD#xM6_a;z_P}!9KQ9J}Q_%Bq;`^v'
    b'%!_b)%e28x@ESKcrpIydSEV+?5U|xEL+sp-L%aiO_Gx3Z@H8#ewFs3wp!V)%3cKt8d#oAup*)qxzp&r*jv^i5>FD^I9-K{WQV=7J&ApJ'
    b'#HLswr?M66IMr6X?g0dKT%lA&P-X)Q()uV7D`s?;AzN6#Qc9bv<djPjEk0wco0Q9I>NynzshDI%Gnn{_)srS=`@ZgvM=_)@(*Y}^Plz7'
    b'I@+JnBo*^J+>LSLQMhP`!r<KdbHHj?W$og?2{L<d2kmjKWV3<P#MkWB$AXOS_f%H&NkxWktFay|QW#P)`+#@uqf*e^S)rUl2N()8RN6J'
    b'G>C9s-yib;X&H1BTVk?JH0Hm$!v3ocL5>m`L=_Jlj&{{ExlRJBl#?0~^>brC7V0l_B4=~y^pussN@wpLcgDnr%l$eKTz1M&xJXp+wH1w'
    b'26crsHVOEWYciE;iEj4|$ZjSK0BZHdyo<1>ghFr@ghkQ+Qa>3j22Ixw7))f*A!u5-+<N+1+WRu>jqI+Q2hKAAockBsrK`Kc0%z8|o_@l'
    b'ovQvbu1ne)_oI&LVZ9gyM>E@&(WzN&P!h0Dh>iAu~nOw*Uu*qwpH{7bcHpYqznV#y{l{<VOSMnfyw)1@;L3%;L9+Ad=P}R!9Lr3k9W=b'
    b'u_=x$<thi|mBVwfXr{W{Dp8<<fD6*mJ=LJ?_7>=<Tkcmlpe$MdXwav#^21YuRTWWGyLC4jgDQP`bQueA@%V&pQgtL#dU?Cp6!hekA}go'
    b'8WM<KefV7F1gBC{bQbS;oq6OYFA<RfBx0(x9FE1<6oB=PkiKxBN>@JMhm1p-jdpXaF_=s>*7HjFO8!w_&54x+lF(MI%AeF9DIS89z<8l'
    b'xllo85R5z5hvv(WV%3N0#LJ34MJxtolnm^7cAyR;8D5+q=OEE9-xGDo5S>1yrii(L}i6op2b?Jl#G<tU*F1kPi^vgDgmyrX`tvP6vgpb'
    b'Jafqw{K@h~rQ?MuAdwKv;&S^5DICFi+Kh>SY-q$Gb+A!>QIokYDE@g7Q$i_=J}jGe%qCK{W?Z-0KLQ$ZU$-t{TRWM=o&>HD_cq4E<QGh'
    b'fS|tIh_K7c>#?!Hg&7nM&)KeJO<nZvgw5}0s*`gpgyf6f8IrcfA2EE0`=HS03o;te}PoKJ<4^}#RGZ2Y>36})yZRdb*FTQ<qV~kpgdm8'
    b'dA6FgTrEzgs>QjVC7o4XhjjFmD(a%KorRmqhBj9x^u|5kV>qBC-Q++?%`Qxu8eyBZ<RNx7^;DsPZb;NzV5NiVI}yajT6NPwFViX3`*b<'
    b'*v6~jl7bgA>P)h>@6aWAK2mk;8fn7STt4vuZ0078=000sI003-hVrVm8W@&C=Y+rF}b}n;o?R|TERMoZrnO8E9keMLSC?KN^HB^Y1@Gt'
    b'?R8OV?`FoBT-unG=CG9kGnnPKJ(1jTFog`m@66nm}JtG(q~+tQZ)q^+&g`UpZH-g~vdM{8?a@jYok;sXq#Ilr~`-sfb`VGdB+KYqX8Cn'
    b'ulDI_taFUTZ(rew{P3_w8=)LZiVTD3?jNRv6&~p^8!KEj(5(<iP(a!lgvkEa+c1T$D})J0%#;f;SF^Yv`Mor&B&2vFBsBhCZL2PWgCQ@'
    b'Y%DP@_X9SX|IXWK21C$i`UEI^|qzcBZhQpWzo&-v&%?%E!AdQ8?TqiX=#y=PL;B+dsk}wGWL8d-s7zNwDhQuP8ECCL%b~E{4Z9V!ZK!0'
    b'uO58HbZX%2+L_PPELo2A(qkt6IubsC@fhATn9AMV@Z`r|w{+j|YI0w1)y%cS0t+u=^@>$pWEMJI_8xn^wb$Nhw6DRiIq<23&x)V?WWS?'
    b'($-~vg;T@(6mp;2?%AdYD{}SJg?>*nN?9!K?*^-)i=ay?G{^^_D^M3pvHSI6#JzM@=StDh@UpGSr$7jIbH)X~b!sqe~_@~Cq@@^gdQ+3'
    b'kwzbu*MC+no=bsf8p>)8FCj{HwenbY%MI(WSfeydLUqsGkg*P1iquUInUKhMgn{{kI7%{sWCQ~oiX^cU!q|7M+XF4ZZYDLV4^>7?g=op'
    b'KunJU;_|M93_Ev5uZ59lO`)_{nRA%<_A6<UiJtKc!Qir8?!aO9x-7ldp|B<!|TuVE%euN54Twe!33+O+)5-k#*{2ry1?$2}fpA{tJdbW'
    b'yXFcPbhU!{)Y@7!{qyBQa-{u=$|Nh=1~4=CH)qv=Lpkt8N-(g6t^?nqV$tY-aeo5`xQTA`h6^&_b~h+rpLkbjAi&`I(CapRL@Q)t8X^W'
    b'?9{O<`2FkJLhb&j6o^QEzu@=O*ZLcSk>I+Ps1%IU*Dh!cwFm11Yg>afEOUszp(EgLYH1I&w%h{jjZ5kz=WKsn*xwL}wM)T9e^`oms@uI'
    b'wD!^WQ48%K}Wqxm{VZA>bYHexQ>@IV=ouz)T-4YFlqCxjYrezMVWo;lD^qh~9U{s2PHiMFuc1TrAD7+vN3`oKHV0$zasSZXPA}wJl6j6'
    b'h#X@oPv{a7%dzoB`(zbVktipAB@;SUER(GX@<+U(z0%CaA5Z4EVm5r43wAsCigLhURIGb51tmNp28L_(1TPPcDyL&l(LC&_lb=Zp|$LT'
    b'ZkLHYueY38tA^-oB}&z0toc7>%`&DsYz4+%<$E!8tT%VTqROVm{1SN&`J@;nq2g!Hq2q!3<J!s!2%sx}fA~Zwz*TNEnh63^e-NVp6cf5'
    b'1C)DHG6eK2<ojvs(@H^5(u|Z&3fi%H3p;rS8FxFwl<BKSUWRRCzZ|e(-QHAVv;}9<c|c}*9HAeZ4wmlEmWjb5s7XFuWh5H*&?(B+Zx)!'
    b'P?D`JYa9I0miBe6K|i$<Y=oGNt-g(IC>0G#LO2o(2O>fLhV>iImci<C6y4PzQ@=SJbn9wyUQJ4u=3NZ5H?{`dOX~bAzFXtWSU4G6xh5!'
    b'K$jVS;eKZ_s2-cAnNnB<vwB2?;_-I2jLxSKjl&2j)hAfta!n07Jb9T5j&`#PXMhHgS`l7SIdCyO>yrDH1Xpe={r6C!#%?lVI+Dy_F34&'
    b';pR0G!Z`hTQ@V7k;^rp&)0*Z`$S6|~g_JZ)}wb=f(>ol5wejU-eFSWxE1ghA4!7Sba|z|W!*1T9-!R|=i%jqRI=cQu4JYuvOo*uG9`rf'
    b'#Zs6I%7obE(hlU2|HZHIYELd07zPM)3J_bOy5<CDmOQf0^E7cC<N=Q2{UHoY@lfV-j1|#X_+t*ZNtftnqW!*+Pz5BmtUlRBCLv^2(BEs'
    b'ALYZ>l&avBj-e}f#Nj_7WikDlnOOo&-?}cvXYr)>g_D`&N*^hRx+F3-*5xOn^jU)D!{F4zQ^w@nORbi7Up#FEGL()!AWO3Mp&Vl;m-v3'
    b'7NA*#H;}(<Mit%yt5^%rF@zh-h33G=ME)q2%j6Ab{d+NMWPaxR>gF5);=Pxp%)`vWpIJCAjemac{aHBM_<&&(T3W`z>_|Ap`1?qBwqVM'
    b'peC(2zF}O<2%U1Md3D0tK-|*14VJ4CzT*BlxAAT$cSLxFjA0Xjb!W_m+)4plNS(BUbFF&^4f~(u>8NY$Z8--Qb>FaA{-QP2f&6_p&nqn'
    b'5N!8@6J^M-U>;dh19WsPt(H^1D&;dA-<I*0Smk9s)#5)SX>@W~wB$Kg}>bpnS^=hr73Uc%ui4!?@S2RXcy!-qKB$>HG*BlGrR4lfK-n$'
    b'4asD3^o7`R8uM9B$;-Cme3#@Ny2f@Xzl!oPS;;a(Fg}`#9XnKgZ+nF&w^z!^iULUJlRU%ZI~rIlP0z$8mTkhv#wlT^v4>!*_7Fjl&<{a'
    b'DE-Mlf(IS(=HC@*JXP+`~u#eIeY@|&m3OB`!k1M$on&gU&Q+}hZpkx%;6XF{><SMd4J~cNxVOE_@(>;al;5+$-!0*=hvZj4!?}|e-7uL'
    b'UpYAZE4=@6coFaa96puze-8gD@BbWr1@HeHK8^Q(4*weO{~UfL@BbV=Lm0hAuhDDt8ofrZ(QEYjzyJE!cIjtg*HNpOupC|r)1vMk$td@'
    b'UT?ef63AjA_Er36gr@jruHigJHW57rKZ_2W~gYX8zA69uI;rFS$iSR#Dc{AbvQ{^p$zgOk62!DslXA^#d%3BE^Q28;0zh33X65gfqIfQ'
    b'qrd@kWHQ~7a(&sX_8!W&fHM)(hh72Zzsuk!gc|0+M8=3nJ6p!rw%2{ivIUqJJ(@)y$ltNcYY|0-Wd^RMz3)BLOaB{cskKau8N<tNentN'
    b'dh|f0e(K=3nKf(ENX)@D7@PmA{PUU*#{S`B(X`(EO`>5zW8KPo?=+`LELatNax-|0-Wh^RM#LX#N!*y!9_$^ww(X-@wnPP3Na-_{kc+K'
    b'*NvI@D>gKg~r|q4S!6-zpLT3>3vnhzo6lNtKpy4@W0gXKh^Nx*YMxb@ZZw#Ne$nv;cwIMF%93Q;e#4}wT54=;cGR#Tf<js_}SX}*YHy{'
    b'{A3MZpy9`9c#DSrVzH+FHT*FR|E|J6i+xGz2jIG5a&`z-oMQZtCw?H+h)AMf@*+SIvljyK#@|of4P6rHvE#o*_E{8)A5Z-dV5(>}Ra8B'
    b'qXd+egiiarr!b26gRYm&;Y<L48+^5<=+8h5g6(gG8NY!E==&D~{=S^Hu+x?Dh>+R6jdlIch<zn|SDJ&)?CqQH8JVDAyxUET_9A9o7uy*'
    b'yzgSLHctK1u_6%%eSTxA#MS;|3FvOt36J{BXF#K=`+<U)*zVq!TY{<xT!UkH(MJou#ud6{(p#wD~|tXR%Jf6LE^U&8XeqQ-KeV)@(Rd0'
    b'VdjGL|pmE#CxHv-+7Td^f(T|LM<V`KHybRr^J##KvJ-{kupNZz&SRZdo$R^+i?4l`C8+a>WYgz-qnlv@E-xf`4-AN{HP5`WSSJPg5^`C'
    b'd<{fUu`M6%Dq*V#)`=;MQc*O2Cx$#fdW;jU7w+ofrZpt%uT*ZQt(vKUHD`L4856Z1my#NY9jryH)&Z;+;7~98f*dfadV2%UXLfar^kd1'
    b'p-K>wzN#kM@g6a56}x&m#6wj($YYwg?*X{qi8BnKy97%2(5XwlxEGin2KFMg<yZB==LqnF$RDa2BEc1dv4_QEK}<x$2gPJ%6eb=0mqIF'
    b'=N^DcMlDQ5|M`ZwH#H8g$Bo#wa0Zfhl_d+@~8Y3UEP3a`x4`3AJokV{2*N{vb7UP5Bz7MVw_YIju!$I-zurvV_+{P4G<s(g`-7E32d^#'
    b'&n)Zi<EE0>F1m6tCh*?w2b6%&;Q0Z&ak1=Z9Db#>740`P{_5H~G;|0W1zysO^%yeIy-YcI|@K;O~wMloTYT1=Ey7Zp2uu;#2{Tq?3ZV<'
    b'c!jICiqW$SxkLE+UV7Q$K_X?(VU5`%h!FTKe43=HuofF#!S|&|<~A;zsdGsyLPd^Tl#+{0KT`YVK!znPU2uLv~y%T`OG6UG;Th{4}IW<'
    b'WlACb@p^#CrGoP+4QPPZQbPt^qJeOVlw#JO|Dh0)vlXe{?+o-521vb6#d@h?RIZmPR&A}j2}vQiErMvC+^-O#+UC+9X*9vKr6e%uAyw('
    b'o$sT~L~NHgIkg8X1*_|bS)4ZLO-}zU`9@Dtnl55vIDCqh!hd6t6cN3*mV%<4sY9ozvB!o82u;fUK<eiV{P!X3LS^htzssOI0a~2cGTn+'
    b'ZZ8^46jPHY1U@4u789DyE^Cjm=Z=&`APyDr1E=0NU>uB~$w3w*fCB}Pc3VU5$)d#|cv{H&)h@}Im9VwvxUw;bz@;D|fe(*^v_0i=p<#P'
    b'6<E(Pt7o=u<9-oO6~;G6gcAoy;05@*ZcCh=jiE=X2h3~^KM455ov5f7hs7=kNaluY}ZcI+iBv-_m<u_xX~BE&y}29`Q-k`&&3J!B~{V#'
    b'2k;6CXxLSY9V4{C2VX^_Z`Jr2%ad|5f|hB5z{GRSO_O=WP(UH5WwG-nMJVVB7i#NI!$GWN<wDKI8~=Q8`ci&thVtI#%okP4CWEHT_9Q*'
    b'A&~%b=TjTkDhmhL6!cTNV7g0?RMWNW4*X(ckP4jx}cdvGD0NTXYHRW^Zw82t{`H+5menf&d@#m4BfdT(ys)nI~R46{$nrP(E+FbgJA+v'
    b'dmQe-vD=eaX!Rtnb)FQH6Nr1K{^bM?A)Z4E$!i338@MO0L|ixT-=W6O?f(~y&+)^!9v~xG|2#Dvl>gnZ!pkr9SMccpekI1!^ao$miOKJ'
    b'Z(D$Ru42<K-E509Els)wd8BuPvi^&Brnner6ibK*Eao>BU)RQMjh!w{fqkI7f+$B~F#15jP-L!gtQ+j`n_K34}9kq*ztI|3{E4c9?^70'
    b'GoLyS)^!V&H^t6XqDl)5(&EQcwN)CL3o530z3Z`+zg&%kaFD$NBwCvl*~o&<J|q>}5au)a<jnEb0uK9|X3HOD5RJWjZ16;C5kPE+>*tH'
    b'o$_6Id-(tkz_*x}3B6*XvNl4ueKM&Fa*2tG^&o{*_uCDKoHNsMz0g9n<%ia1Q%76J-vAM*eK}XObwN3L5)ljNt}>0mQlv*ul@p90(^r{'
    b'ZD+Xj(5~QUABD?tv@uJ8LyQy<G;)(pQ|IEt1ExS2o4#9_8_S3f$~in{`bH`%dp9W+(kKDZ>K*0NS)#L7oMc|bmRmdZg>OScukrQ-vGV('
    b'UWn6Kc?=3v0K`s4^q8gVboNH4>nWLZDImxd>LUhHsB5a@N3c9`;24?Dw4#RNsb7Fnv7#{cG%`Q<P?o#O4bnJd9wdx4_PvB<BiO{Tsst6'
    b'rUxNu&D<H0?Fhg|E0&LQAV%M!!FdLKUywUNbP!E0grg6|4c|WCC>67?+lw#!!tD<rkkSYQUrm@h5B^VzLnTx2iN=2d<S0mm;V^MMHo{z'
    b'|QE5_fejSqU`{oeRnsoxCJQTzwQxvqg>WdV#)w_0m)I_Hfaf*u4=b?zf3r6OzU{z04{!(1Dp!sNUQW=ult0?how5Rwqw&UfOL&DWyFb5'
    b'FZ%Teo0&z|^}xI?VN(DIe+@R|aY-thR1^eAEBLFdBxwPab$QH8`j)()!CkQSJ}*SAH^ro4NZecHdd~W+ka-{PKU-aYL8vwB1=@AhX(6D'
    b'v|7<({4;hS2;A;3yDK?I3P|AxrG^cMPKYK^t#j-NQT%@`3;QOC6Be;X(1D{Nkge;kCTwF8uA_~<mp4HcWKB9HRKSPt4*DOU4CN1kQkqQ'
    b'IfQvD-WKCC9B_v-h3?nIc)>)%>>JYyLpM-sudRD4nPR*o-45yBqDlWD+G~&mKNtHjwTc)n_{%le)Qb92lPLefHDr$7j$=oBR$t0Z;a>r'
    b'K(DDoTZ-CIgQ#91sLzY-{oW-i!Pg?u_y`)~=PQ3>0GW9b4d-0@p{zTgAayH^vJ1bXSgJ0HZ>5{WIHHr<gH#uVwAn_A84c_-QG!P`F+GO'
    b'Ko5$7?hj}w=3bsvjObthUUhY?I2gLJ{@Rvk~#=E}{dph(7m!s<k8Vd20_O*>pqV^RnDV3v39G4?#Hv-0pfOx@N$2z0<r&G~>-&lB^M>U'
    b'n{vD!3bKwqnANt@~k|D!g%wi0x3t{*#Jb@d@?~6NX}&Q=e0jHYT#^HVD3Jhy~x6dVvHNESX1^e^()i=k}$xQTS>KI~4da3OgvAKMyPC!'
    b'g&G>b<(LM-~ZCN<;Z+!f2tBHI8~1SW}d)4nIHchX&q-FEIKNGJ(skTJF(|H4RvI@a|`Bs9i}7xJ}!B1v`hVvr0cX;Q6BS)@gXreqZ=YZ'
    b'CqVl+04DvGR>qde_SD7bWJ&XtVxq$e%TU^_kjaW2JL1BT$@?Xc0SD`ZSw3ioJ@EU~$45ufPu5PJ_^Xf+F@6G<P|xC6DBf{2Mc2VF2*H0'
    b'ZuF2FaZY_F^OypCWk7B2TOY1jm`7k*?a8NM764?$P2YgDgG|GuRT&v_jUcJf3i?EbIM<*H6J{9Blk;Q%LVHE2s&$ey*FEWw6rU++6q}i'
    b'LG&T1>D=}v-RPrH>p6zIWqaKY-UVTv#pqD+FdXIGWg0P7$~wm1GaG5!JA0T%KiAIAQ?TukgHk?E2XX7a_}MCHV*(d>1gqW_E~0Y02!F='
    b'_6(F%PF?;vEN4BtPn~=kl|1Pniaw=ZzoQ3PZ(L$-^-_%v)?F1&NEuBa2l<#kPl@bJ^T~u$4@X0%m)t2e?Cy=kBU6y2`foqhb0aWcL6q#'
    b'!vnRgXGW!w(dW&hcqwu(}36iMg(!7PTkIg4*^yIfUWx{!?<`np87tM{wXJYJ(GS=mA(yiC%r|p>1auo^M|$;?F5PgsR-4$lVRk^35=$x'
    b'-%yPtzo=~>h4TY4c!gnI?}gzkQBI~1DLV|OcU2c%g=O-TKnJ@*GN75!FbuvvSPrJ9fyVxizF_Oak@b#eHn?~Q>q`21`ZDK+VeK+!D#|X'
    b'xCC)WuE+q`2bM*i9iwx_X{EX|J+<`}leO!+Wd_#VT_(A{2pdhuYpBB>`@;pl|rafFS?O_=C4Ij=o?(3)3HYr7m>A?H6nARx8)Xa*>p6V'
    b'YQDW+^Q_6z*_59SVbK^l*x6&A@128!%tiaxQ!(u7HsQj%`~?A{9H`{?HwZt|dr>mW>aU?$@sb31HP6+_Z>(4cHv1H|7et+SLSvCu$U6{'
    b'@``vC^7cB*&LpyFP=q@!w?7t}iM_J%zNIYGJvtwpfhMcZl&mZ^fI^e6jm^+t$NmYE}8OnTpyc0O)dA4Y)9vNEZTOXe?3@ZFYSII&X*aS'
    b'XAu6Cz**3FmphR`$~a@1b+rf@mUfK;x(XoCDSZ9yXGs2U208kkmH-IU8g|fuLPwb$9?7f_n$_WpyfG8Vt{^(^=HtP!*s=-{xx%jrPhHb'
    b'n?~dz-Iz=A^m+wIK%766v7B{Z1wh)8;7XbLG4Vf->hRAElZgMJM*J=SPcnlmt^E%Yuf_RP!X_p>;Qr$lm0`DYlR+uOGVHFF=8|0IVlKN'
    b'cAyac3eF8^ocLOwr*@YzLw{U58y_NN6BoyTO|3=$~n7BwxECV|QZ#hxAP_;vzZ>-EERiBGh-)$ky?ILDk5ttbFOA<*$6U(f`Er^N!H@;'
    b'x`;1+jx5ZRXmR%grU%8oh!ZO<~qA`vhr<V}JXErl^Ni%IOC({&#8l7v^u%ztazH(gH+{CK4OsFj-A-;2)?)H2T{&o|JbgAC_l9NLzA81'
    b'*{HFiRR+e<$gF)$o_NpcjT|d^N>#A4wHSU%wp<{hlRQMK8fA;O|+T5EM&o1)_(!VtfGGFLWzCWK!TQx|(!4IF3Re)5H20yzf=I<)U|K$'
    b'G`h++TYY8P29%@QtWcJ(}9%sI*wEn2I8$fv9DlW9K=WOB~NP~FT%%4*qhw@4)n`gPSbv@p6NaM4n~un$00y?mtwC`?3ZYNI+Hu_4jB#y'
    b'b}EaDzq~)P(D);F{{nZvkGp@JyZ;?`zn{B*g1i3-cmG}P{@=L!JGuLtxcd-y-@x6k<n9-9_t$av?)Uk}b!5K0U&D)uY<Z2fNqv9E9wtr'
    b'RQ9@q>-IS;yvyhe89YS~Bb-;d;x}HvCvt~3Gq+>pmpO>g1qv1;OT%?bPkWp|7id2HUmFSR<G^x+uYODi~V85jDxdYG9@ebCe=(s=z9%<'
    b'S^BfizdKX3CUvTN!5Ym*&TyxwUC`(tmhcD|oqy|Da=dxvCl-Ht06Z?foB@{3LK)DEBU(r0Gkp&Bcr<msWO;=rZ=ju6*Cd-B9jqzqtVQF'
    b'0PK9mny@8~;FzuePIet$P!lY_*j>vLh=RB@xcoN7UQt1Hm*oF<H3}pAp=5gjOLLW{#%{j$re7KlL53Ir5zr^;;~X*XT8Rjb5YI=rwwcU'
    b'ZdCOHF}L+qnD?BW1zLA(cxQK?Pv=~k(Lfe<H%kDh=v0V>w}Gs>ld$Z)VOPF9k|U)uu+L0h(rRL=gtjCa~*zvyQ6qhb4x?Bqb2H?dP{7Y'
    b'<JwAxe@UALCGi>p?d>7S(Li?Ua73lXxpV0z4vyA9WL+@gkeUPSkfIKMwB?pyG4~VA&g%>lP4n<MK7Nh8^>?ytHo*N$vOFE=bfDEh|K}B'
    b'1eg$a3tAHB?Aq;d7sQC}Fyv8I56M*8Le=C6Qwg|#*pnX6m{ZW=5g?PJx4gy{Ex-8>fbX$P70(}bTR-}KC<pV&c|5cWYLC;ZGfOZ0%^tL'
    b'P?1^VzivRq__@OQx;()S=9(4#<a06VJ&WqB3oZv`3#x&<iixitMlunTk*P_t#^x5S29mI;OqyJ2E(wiUnUQN;4U=0#cFgAbST><jY>7u'
    b'j+)Sv!U6E}8qanMLGhwiv$}U)=P`GXJ}0#8<)R2;e)pADEN91>iIEfh=1%44*xH0+{j}?@4O9d|r~W?1!dK5rm0K`tUdRn8q-a>o%a~n'
    b'UJaZdG_r_Z(iXxQ+1xt*gQ6`usY8^KhNsQA-`#^$LF<Be;$<20r@=NHq&;aP>y=w^El|juP&HRLjk+<?AweB#$|c#G2LxWTDE6(WgDx;'
    b'g7u|2#^06LjSKMJor6DB*bSdILGO*I_a%s%n`Q6H-e%mMm9*S#zQ=^N@i#1HsB@ApSDxLKXI+wKr{%O2!mJQRezzaUv)AWY1$?dhFyN('
    b'te~RCMgS_2sbmtW&P4n{{+s&@L;%ydJUTIgBX^UZOUa>3Bu_&()gcjvl=jYJ90nkqe|0K%+OxGeMPt|#aU8co(4kO6Zgv^3)E7Va3<l#'
    b'PMYrD~f<p^rK%%)onv?y!xAjd8e4N6tOc(`xb=U}4;egALpZ((}e>bz3ZQxM(ZQKETsuncfN%ZFd4K4bn3#DlDuNo`Pn!c7Spp$*{vS?'
    b'2Fiy>}buXUKm|-VTFt(b&AwYElaGNhyFGk<^U{QLDiYZo6f^2kq=IbY*R`Y&R!OcLR%gFhkK4zah(HuQ8)9Jp;xQO2QZJKlndhgfN-tG'
    b'uJ@8FtkguR~V!(iRs&p(Y9gwx-5`+;}WQx>O6-_N!H>V@_Y6Uh<gCylKs$@=h=<F8H-8w<XLOcE!1@Fd{dTjuQT)eh74s}WxOAXwpvMH'
    b'O%B;Z;uVOucR-fOo@!9%T~Ozao5zy67ISW;H`O^3p{)H`p*hStD$B}m>TwT}t)RyT7(U}Nhrqs1&7%kNSk33r#pThH^K}j4%3(TR1D)F'
    b';PeI(RWE#!WJ*e|;tk<O3omada>vdaJbzXT__R_qaMw1i#ryT4+na<}bxCV7%Sx$$vKXO=>v3;9;pc5iN`^(yHNt*9A-D4!bTmYF@K;{'
    b'vykCJ7Bx!OXg^&(4|Fk=$Aw_QI|5DppI9yAF_Q!asWFS5)NW`M|YDvlq^tgOc^L`M#S4>=7*U)g8aZZ>>uuymSDcN#5^noYZn7e8P&oi'
    b'I*;|F4_C>u@XF+Z6i`<r~c97P2wNZCsjW6%aah(c0Yx;TZ!pxoJMo=IQ&!3nvW5KaLktM#~H1g~v>mUyc`^Fj;;yUg$Mhy2lHBCd;XO;'
    b'm;<^v3%hjljY5P;iSp(YQ8XRvOJ$Je8X&cI$!vv+48e|q0emj&UoQ9^P|Rl#|v_n<@@=<o!OQL^M&_qmSnzg+?F)lkxvpd&oVlZ8NEiY'
    b'(QEYj|NK(+?NavXQugIi_KtcsE1iE)!~dD_>fTEZN|Zg9USa#6Dtiej`-V;A)&h7bdvhuKgemI*WzVP+!!p?+Ymluilo86oHjh&FqVlm'
    b'#tdw=ddbSyrvS*aC*O9u{72BssS+We8M%FWUDSKHddnYwtkdCMF)6?0>3TBMP-mpy5Z_QW6eab887-al*Rv@PsZ~lMGpOk&<wO1+giz-'
    b'HajILoc%xEX0I~d)`=pIIU80};92&03HDw{;v8FesP%4ij%K1SCt8fLVU(H)HLWONUsJ&g7-dW6wIWg^Wsqp~yVV6>FcDn@;bu3<FHXe'
    b'XmP7~RR}9!7f@RrbkKu9^i4<~oX(uZ^`!F^AJxGOMI?hBHQ3=f9Sfm6XmZnK_LGoUQ(XX7sraWi3vYO1Mum>mRl;d@{p3+2&auhF{C@H'
    b'Eh$XM_9X9MRZ*v?A(yvJ~|lQ!|)!~Fz#h~o@e@RWb%(Q+&(?MzZlZNai8)`xSQdn3|IEj+raQJ!#`!|Z#6QUZT1&n^553MpJR9t+eGX>'
    b'rYFmk8DGTkBTP>Z>zG;@zW0jse)Hc<wA`NBklruvVfbE#EB#0>)6>iJu<lv-Bg1#H%@%{K11m67d@LIu>Y4lshAZQSvd)rp{O5KiZ=aT'
    b'q-@))I4SpZPJ2m)^%`{(~n*9EX;05aVp<I7qdU`Z^`icAmbvzQzk$x*#wv87aSaD{X$s~Uv8KCmjb1#%@8qss{8SQrt!^4{WFqc^{{Wf'
    b'(RRjwNdKK6`F+ixa%E<B?jUdQxzXzWG_UZ{?P$`#ky@BBxW%=@e#*V*s<D?0n}i&>fXUtgwk9>SKa%=@zM(~<vcR_1dpPU*<!X6x+VpP'
    b'jiJeA$`v)vBZCejWTrI`}I(_$NAefi-h_%5?Ch*3A3#-)POePycsy^z5@{PS49a@+Wn0oX2Ity<;-#59-M8(7~S>llh#1ULE;kI(B6pe'
    b'8Skwc*WSv`d917cj(C9uY-SYZ02_Nhq0N@Pe_f;e4fMDoXq;C>EK=+{Fa=|`Fc=C{&5}o_jKfQb2H0dp@Y}x;5X;$oL8fR|2jAG`53S2'
    b'=s&6>e>ykwc@f#;GRt2!E^~b?7^ia%3~okV=CAQCo$vDc{Y(7LIrKH0yRGePVI>Wr*2Xgh%5h`)b-}haw{K&H&`_jh9UemAJ~M1KZW$k'
    b'SpIxPDb#a|Eo4oq-_!jy$W;#j%_gXLW*Uj=bHMzZQPN&;l7LeR+CE-9sf+?*=$3~xT<9UhcNYzQf4a)ZKYr(R*C49ZVzSQroo8vEOiAD'
    b'lcW1ZwI^^1XMvxJ9pczlaD)=9I%ftHA8ah=nz$-cA9M_z!g47RLmmfUWz0ovT4q}=as3`&8PR?t=#Yz2GHsN@DbxFHs3^-CcSXajy$Gn'
    b'gXxOX|v@JpHwyMs^efhTuN)7*JN~uMRc^VyzMlY$TydkS~H~T||P2DVy~Zbytt%#4kkxEmG9uU0dp=A1Elddo~^+5K*?`XJx6$<*a2;`'
    b'%tvy{I34z7F9R+cb3N5TQ<ak<Qx-i1Yc{Q9e3oP)yVSK2&E+jNs;h}2z+@REFGGfD<v8C<FO2GpYJ>*bQ)DfOM6rbw6+EtGc=D`<O~4*'
    b'3=BOj<ah|uko4M%(_c3e+RHx@ml;>$Mq_LJ9&#c?YhZIICY3aV!$Lzuib^q*6-G|7@k?#~20XDQDu7>y{OejnYr%^fp%F#>fmnyo5NZo'
    b'!kvC!^$|Qm3+qC$J&-jDwQe?Bx6bXRSHpbf8HbWGS^W)hJX`+7r!ey>nH?)yzJY~mUvt+s7EizE7UWO*4A!rhK=!a0fvLq60D#?7<3?@'
    b'S$76gCw*O$0zJqsXqeeD88IV+r{3m4Y8p?`4A_qzS(dCtW@<;<SH`!tO6I6-3ML=gQmb*eN6F8ost5IW=Jlq&9ohxBugs`%q0=m|4vkl'
    b'rytX&TRc+{jsu;yBAmB7EVngKg3ir+->bmFBpMOy>{rdB}8NPnxYSe~t}z9LzuK^p|rS)k9Bdsp1X^Igj&;zVx{`XFscjJNZOYcmME-J'
    b'(<tpNjntie9nn!-_(}oXzV1Vs<hKn^p3vL#5|9KmNchxRgE0#a`rQ1($1IqGDqy3c@|N|lccJ+182^064`m2xApg(qI2fyTxau{Gy0LU'
    b'o~>1-IUMIaj}%Kkaw@$eJ#(Zxv!f*m()5;p?{Q=2d)C%j55h}3YpqH-T}X43UfQu?`bXzwI_@p4C7kPwI-w-GxeX@BK&1$!&B|SSND7u'
    b'fXIK)BgrIb#%^b8g*3#NIqoq+G98SE2lE%&Lpo~%}LPIt}t>6iBJmZHjXafNhWOw0KNhl$+61**07h*TjV1rPCB`%bZnM+9|guSFt5^Q'
    b'Eursl@T2nS{w8rZnvC)0kamCmN94&@$<2ijUdJs6|*sphrOr~nhiwl<i1{gd7!O%&44s?j@tSkSyDRIU<De7$pzN1oxPU-<azq%4Qj_k'
    b'zZBx=IsIYkx6&=V;WtmsDt<W#sv(fs3!a52<7C2928coC;l^edhZa{<?|1V^rcR?-dogMU#G`hBmWzmI|-Dw^Zm6VI=*g4Ef*0bQ?AAN'
    b'foNRC)JjplK(qc*nG`<SA{C?Y0WH-Hhw}FIiowxVI1l2pY`g0n<l=)kxus*)8*|Ndaova-{t94`|L&=|KBz7k6fNkcb>!k_cZa9_j3xZ'
    b'o18hm`dnHQUwQwa&~fJ|zsJ;fhDrlSr;neb{XU_IuXm2Pp8ely;_tjZoqldUyZzs3;y=71oz5_v-Ts>bJzvVC`QC$aPPttt{|Y@O(DSB'
    b'Dn(syQtj?TXZTwTL?o68Z^2)jM%K7pZO*|!C-(vY!;w$H|?eeqtPv@|YyH^@Ae9uBy!`iXo?D2Cn@s;;w&4II*pK|3JD5k_$-WPTRGFO'
    b';(Jh_nB*S;)Q;?EE=_rHd;_vL3^yIB0!#*Dl_pPr%r8Y85i$EIAJ>nUv*clQ22Unl<C9V73<&ldmx08mQ<1QY-O00;m80D)b$UNFRr1^'
    b'@sZ4*&oZ0001HX>MU`Uv_D8bzy8@Zf|mJE^v9RSKD&iI1+u=S70y?mZoS%ypyidL$;#qq}FR^oXb39Tr7}iN~lmI7bGpKT>kfM5THyso'
    b'+Mkfde8-Eb{}+~J`GVyubWQP6)VY=sNiE=cU$1(PP9EPU9tnnt6J_zQA<)+K%y`v*?}Z(Ox|9)pI;NPV;it3r8BW>YT1!3YqzDyW`(SG'
    b'q+y-<LCoHJ{5jgS+rAU!Y&QGH&AT`MT$2@{z!`U=AmecuX1)`Fw=6s_%$KoK1U&P(A1)y)*fNQ;EMbWgJ8qIkSqQ+EIRtd}`}*?z`bPQ'
    b'k3qOcs*W-cXMLb@zEY6E8h#eNWalv_zv(Ry4$8qz(ahHjkgigR9gk@F~iO=cmU+bHz_2mb2_TV^ydqHT%xtE1W;e>va^T^NrxX5DH1$V'
    b'jh@*++cxLL^j!hsARh%&Tr13wCqJc)fLq}Gf)z3?zGI?an^5yX+}0}Ddecm0ri=#6tcQ?`tF6y!Yiy~uI78%Az{R!$K537RC1=SB1pbI'
    b'73}`4;l8z~?IG7J>T)@(%doVu&e<u`qVKWo{4-X0`;z)9lbeJ6|m9E!=alfwr43$S<p-i;E*_$wUj}Gb?*oOIgc#K|eodN?Z3b2eK3Gj'
    b'&=F=f;^~5k90A3k<j(B8hBw~OK3`#Lt0lk%saU6EK--;A{FePu&Z@DuluT-<K}?Q`7W$a)rg)HLa|#^1xUacBS0q69VZXy?-%(D-Vn|J'
    b'n;+2_!04prFo$Y`4Pz0(TYRgUzH1HMU&$NMHtO(%Ljx6Wv2_Uc6=8X&lGVsMhqlF*>Y&08n|#F0J(Ih>u?Q<WkQM7d_ZHbm3}GBIM7-<'
    b'EPMqsK3IFM_UabPogbq?mu^EnxJ&QiMJtpx>DX_GSB0vL+p`{x{Zoq$`jkt$0y;Esy>Fupb@|Q1e6#Eu&0x!J1on&0+N$0>efl|r#^C2'
    b'C-{bmv}JTNGMJ!(L@_0pjvX@zu2_qF^AlCYNOZ__g96&rIQ?jSW$UP`<*D9b!W$0elc!fqJW8kzJ__Go#9$~9I`RBgw~a^6Y6on6iQ67'
    b'c!@4rIv=DHqaIvB0_`uoY33<Q1W;!)ht5JQrMj=?>@UkYP2>@0?f7q1)EgE2NpIM7eu4R0-X)k`C_jQlKy66us@xY{%{~8+LQhCWe?RW'
    b've?=@o+xyO;no|?YrVUHcb7Myv}oIIsyWVE{DqZRla4_205=&MshqUsr4q@WA)Jud4K)pyspXv;fAG{Vx4uiSIRk&C{p(w<`-96C=2_g'
    b'a;yBOrs$?nruO<!jTE)Y;{3#~ri7w`o-~>Z*pUP42cGCQ`>Uc;%_M&V&-CO3rJ;s~_6(TLAhz^(aA}GfbUz06|ATd8!HF>HRm-Fko7sG'
    b'+Mtdkx0<j`Ss+1?wTC3w^Fl<-!lYN!$5mt?L)G!ncEushL;)nD*`aVIaS1oe(G}FBx0^cuO9ytkfJr^fg<VSqz1U`$xDDyJckKCZ}fQL'
    b'LRvSq@fJo5{jbhrXOJ+n>;aPlf9kskEdM|$>C5Gl?=tn-+Ju^H^P#x!VGXHRBNigjY}Q<1P#IJfBUUi$gnhj-Uk>7VP%x7RmssC9O-`}'
    b'W<{>q}+x2|uo`Z~l!2KNEnqIZ9Nu(jO_xI}Q=Kxm&3>`n~iS$sY#7N=yBq^cDu<eGb^;^}aPbVWKvk9RC!wV^fX7Xg>+#&}R~G9b}p_W'
    b'a-#qH|sw>tv`JHrun~B0_+51Y;Qo_TSPm^{l#C^|2nHM8Ui-Q>hOrrohbH;gX<{XS|VPypQ_050YuKK1CHZCnDPFlgu1aso3@8tDXOpY'
    b'$%vk7JeCe)O`^O+&&A+NO_8a$@7$N@+u_1sZv7i|_fR(rAyF(C)(_e(F0@^Zv>4{0$x>eL8l1RCb!s~~$FK{`Biuv&%xWZsveM^yW~h$'
    b'47hGLm^*vM_-CV<M(ZQ~ro}yyAA>mX{5gg3NW_}pFJgQtA&GohDMKx5O#*mBS16%=^6jWIqH?ewZUnN-GIi|RVBbyk?=3CE7t55CqpCP'
    b'>AHiyBT25Sv5%vgA4F-DkNT>g#@qgpL~$eR}<jkhX8zG;8hdx>Q+e;`aln3=a&jMttMBh8d&My5j_Xogqa4bTe%7}<dyD@+$I86GIcR4'
    b'gk|n<nCg`&0Qk$t|rIl6;@)sr+P#|LIWAC{hI`d#G}j`e%0gIQuV9O9KQH000080001iT}jq3NL(ZU062dD022TJ0BmVuXft1CX>MU`U'
    b'v6)5Z7y?f?R|ZGQ`P<d%~Km_NrHe@5s4U(PN_-Tv?&8gN&`2NVuhki#SqezX0%O7Zzw36#kN3xA+GbQ(@mZD-JI^_zLRYZaiSJ^bknUq'
    b'KTJ2&3F*p1=MxCR{e3>?o_l+9xdBA~_`SZrUPwRp^FE)4bIv^vpL=g|&h1|REUiYPW9Xq{u4XjM;NhlpWt$vxF?sNJJaY+=)ib9##we&'
    b'oAgE`+6D!3PR5Kxy%Jqo98j36EdpVg@u7^<1B7yH|%B1bI2HLO6)YDSEUaHsIlu7q$GO3ZO>*?n)t-vd(ve-(!JycFfZA>N=>wf;nT-~'
    b'|&tD$<`*9p9mKFMTK(cg8Tm&2U>L93IQNBw2H4sLBG)yVu>Xq%ZmcL83P9zAKVgXyCwkLf$dC!cw@Zfok1pFJ|{qZjVT`N`{-jb><ip{'
    b'zaFa(b<K^V&-h`wn~@@VT^W?gOjGzk65ZMKw33C$3vPZS1>ueK>CBRS%f<Uhr`InIr6VAJ#rmnRET=%KNBhu*~vf6J+2#6?_(aCaB;qY'
    b'1HNK&0@!z#qS4tb$N|JUA{)Aj^B`@j^B~R?{zuqehang_+PS=Ygm^2EXm?mlf`~C3;tl1`Z*8eN2=gcvgGHrEcwx8!4GNG@s2F@yq8hW'
    b'=Ve*0V@{TGP0Ny>`C05-o5hYJOMTvv#m=!T*S9rGeOhE=Rz`ox;#ZSJ{>m))zjW%?_ay`NM-yZ9(Ed#EkvRh1OYuu7zJL*MW`@8UD1JZ'
    b'1EfgOv)>{@ko1t6}L#a2?`Rql}zLw^P+F|JU*kizYFfsO0fj>c$|48w@C4=J&9$)AMyxk%2wbTw12rO-iHV0a{V2ld{n1HXgI#3smg_l'
    b'NJxp1tudS+v^Ib0iD(ij%f)KdbXmBB!Lq&e6axfR$O=g#LG&cOVZKqwk-=E8M>7B1$iYWB~q0DsMK5MSvi4)~*?Wr3DxV<fc7TkQ2Z>;'
    b'do{X>EzNhP^AOl`^@NCBfFP?`({OTe(<t6)`fOD=rNLxQ1A?Ef9@!foOdo7HnP`4%9bsHFH9@qMtbqd!!k%9|=Wc;j-Frb89pfTCqgPg'
    b'j!+?r;_Hd3yHp_md3KW@QO$%tY)E#q=c7y=gpaK51iJDvyNNU5<Y_~XKO={2sMS9LQO5Fm35RvTA?<ZxyaIZG~SAq@zO&Lh8mUy>VuI+'
    b'02(7pLV?yu^U}sJ)>}AO7p?=Vb&WMEny|gBTp4Hy$6BL!wYgP+6?P`Dpt&v5To;%ZZjCq5>t7xq7sye;MZrZ3%y}c3DUM>eo{<nu^@ZS'
    b'SJ3<Y?Sb&QKBV4O5<eeXcKVG=V)tG6Ji-$OGQwYqU9ajJ@GzWQhz!`W!-PQm!fC!Y-_kFK-MNR1YwE-{6MV5j^bbp$QDNicLN(!&!Dwc'
    b'-1sxw?l7s&XU>%uEfH6yS4(z+lQJiVv+9MpCbxhmM9f{l&QP>>4;!Yf1J7A_KPrk$cB2K^z@1PQTNG&a-Wg@&w}ROKKJYkjArP#2_Moa'
    b'1G|o)!zYGzOt^nwlUBP1&+HZ_YW`_kM$H$wm=jXo`j9wb&euH3>srwrg4rSEE+ydvbx|XiJ4ZxGEf*3q~AHD1I|>7vw?>;n<nvOQCAMh'
    b'PW%#7!EeaTQXHh_Q{wioT6@P!#5c)V`1<k8+D5V*M~z~G$t5mf|_medaH`hkS;W~=C-D6ZQM~7X`LMlwlvHO16+q=!s*90vCqJe)XLR`'
    b'uDGJ8HCj}L?9vc41>_vag#>)|%$b3bB0DqN@2i{{C@v}~mQG8hv*IGBaK3OM2$vQW+Zj0ZRQdvrqLQKtd73OCQ^g^~99p=q(7`>3hJ1v'
    b'72Dra4kh5G!*TNl_M*265=xE5_L9O9bPm|@}=A6NJsAkftJd7s(nj^+NI%Wq=$9wkQ|M(|4c$fDk#YRUWBN)iZ2b7Or6d8thL;aGzfq7'
    b'IGbG9747b1gU%n^#MdgX~cykpAA6?m@jE+a-cqbUE{6Uz*E7dD>q%Za|0`A%-;{hfH<xww$t*D7!;#qG;8agpB?rEx8Mu8_rRTV(i^GQ'
    b'3BI>ty&I8D1pAdu6yuhQBStN6X`J8E%u|X&F9Ah7ZW_%Vqdc89rHtyOyiRwFNB#&87FP(*2(dmp{juEW@=j+%CiA&v9Hb+#r7*B*W$R|'
    b'EvtpmET9o@Io2BP=*_2_+lA8Oolhe@ZmDNMTY0e@Rc$=Uxv5K@DVb6y$m<Y@NO9{zdyN8hRg3CHp+1M{mEl8e3blofD9iaZ_hIPDtUXB'
    b';pfZSvkbpL-kxQ6fxJD-@C)VbS%zOEZ_hG(th_zT@QdZ`S%#03-&idl#4nM-Mj1X{e*Y)KFO|1{87_ZrVwK^S$=kmSpU4ayL&wlDbPOF'
    b's$Ivl!3>`zq|DVUF=1Y#T9S4kT((ul;a2wav!)f_mwqu8JJ4xrA9|HUdKk*|V=J7<n0TVvy`+(>9Zo+E_|BA$G3BOI^b%g(&#On$Fu*4'
    b'e(|6_^IA^aMN&n5hFi8m5HDDlGxf1Sh+C%i}E^9b*d_<X`&D)A!-KT_gNgx5&CnehKPDe@Mf{1QJ>D8Iy?CzM~}M+xPZ_|Zc7C4P)heu'
    b'+O{D8IyCAe3L?3xx7Z{DngKCH^9z{1QJ_D8IyCER<j3#|h<^_)CQHOZ<4D{3k@-DwJR1FBQr!@e_pdi#)WR1=ZMks)Y6i{DTVq9tEFL@'
    b'LdZ22MRu};F}bDSivt+@XGvED|oMhpRVAY3Vw=$pQzx+Dflr8euRQIDEJfpO#X8Pe^9}Htl-~Q@NX#imlga@1^=vq|D%Hc9|ix2f`3rK'
    b'-=pADBJZhPFyEiNyt?aO=FTr+obe?aZHw8igIo)n9CyJShH3vU!{sHt##9ZTSYYfocI@E?%-g(1eowrbO?nwN>9(-nHSD;CVK@VuIL!A'
    b'_jeMe!FKOh1##lDFfB_*kSy=!|_kvQ~z|S-G!<dMkYedfvUUSx-uQ?ab<CLD=qUX!b-gB?-96bNRr|@hSJ^$Kw)}F6F7te)q&o}uK`xi'
    b'ZjGmYowzI(so`I{DbZr;u&_NV_1!wM*+Uj_O+j>PHoaX?beNFmH$iQQ~sXL>Ut$uWmnK$1?24-*cj+eHn3>NmDt)ch^TB@X!$hkc11>4'
    b'(9KXA3^8b-e2M0zfu3q8e<bkA8*r@3!FsRW@<AZ2+HlCXH;W#==&-5?}eLIqJ5U3p)jYBx~H|wt$Z(i6E52pZJ1JY_J_gwS<M;?IsUA)'
    b'31P8f8t1b7@>#Lny*NvrwW<Ai6y$}zW|Dz0&<9DxcE2<?@zyu!eCU$3v0o1bl<m{7v!ND`U}L93-APdVcq=fxZv(CYU$6%g!;ULxL<8s'
    b'$#(IaA-x^p<W}2#=zt)<qsSJDj7~oUNdE{nwbix>3uHxs)N0$p^emFQf2ND5O?z4oY3-|RE`}rW-6%isCBbGe+>5BzlKv+E{m)AFdXfF'
    b'JkhBBO|GU1MO-)Z=1*HskAgMUYje*eR{Mkb2GK}AA9^a0&yPZ;y{~nQd&O=gol1&V-+YZfOw;k27nqBNGC%MsJ;Nw|>0VBV+o{T%9K2}'
    b'`&^f4^HGPz;_+cEwB%p#ZZV=kXfPCo>G(-%V4(sfYny9@_`*DM0v4E??~NThtt!ard&;^<)$CrR9un!XB}T$($EB5oM(e2LE%u!$4%*~'
    b'DugV69`5`iYZ?&njDiqbGe4NOtzbCxMA%t*xMry<#*;H+OABsg501(pALr!<BveC|-@-X*apj&>Z(A^foq8Ycr-7eTl}nKcLv}sMs*TI'
    b'*yKt{~W;wC|HX$S;8h=Y_bNT#hFI7@EBV-z*f9q?!w57?Ru3Pk*)@@t{!t&fEOCoBC5UsZ1(v9OdkiNyS~UgzLUh4o&_+%Lpd!l$oncj'
    b'<D5`*w(ARShCeyQ<%RV2AK=TTj#)+x%mLhao@A8`M;{MnzvHNeo608QSZWIt+Ouf;07?oI2KO=8_^gWBi0|A2?)d?ad0Q3HjPLR#p&En'
    b'%>k$x(&lj9cLm&CnM?OkEKqM2K%?KR^$`7N}nA=dJn8&&Ryl(|BTtAtU{Qm9GUa1zu)F{{g0RO6>;3W#Aec&92Rlp{%%DCD_xWv23%M='
    b'(|p@&~-!zL;WtNvtoF_tk31GA-y49w<EGX&ns3W`_Diuv43Y$tDPseF{mXB2iE$`6+FzlaKcEeXn6-wl3i&~F>~y>BM9^Mppl?*f_MS;'
    b'UB2tH@`D--(%i#}XAU^((a(@b4D=7l{66pUMBON;KB1q4ELEnf>2SRG!kD>fbJvzmnSfCv&Fq6JvJK|8C|i%1>1MO8+dnfj+ONeZE*j`'
    b'aHCb!(_I^zTda>b7{PhH~PMVC)Dxklj`^%v*6=+H9Wu1nFW9Fq&l8Dp^nS)NxDwoE-)aB%L2doL?%B;k$wrJ^RM<@dy)`V;I;|mPXMOl'
    b'pGmW1-=jx}a;J1Z?76{nJsFo^3_i}TIWQUOSk^H+Z3P-Kf_L0*g^PKS76Xdt!rfK2i?I-Fs?lb}33knA!r1pBQ0UE89C0V7|Nbe82s0p'
    b'?I0V*&v%ASmn||q29FWbO6OIUT>Ban*cRUP(W2*UxFsAl_NRp`lcjm6+U!d5s$rx>H5{7#}7~g}YG}Ql3KOuT-lEMGrkW8*0eJZ5h_6Z'
    b'3G{K=3N!=fJ2#xRaEvb#HpAq_3{7D`bh{Y$F86^*BEWBoABxp2_3`x6kYraNi+146pXpI8lXI|NaJm0H_EG6A7RP5K5Z97W+Ife-r=TW'
    b'#%hAZ$U|m1#Q_V@Z~u6haePf&RpAY&id=9|s|xv$^pD!t`{d^bzXm6p}uLc=*>7JE3bW?&^upf(fsH488*$Zi|LZ3T;5@hjA;rW(PKto'
    b'5(EWxy2LMF0@BBIfI{X?0-J3gG~4R5ISc4U}qM`f3dZxO!w{6pPoTFI%dg-b0cr=e2<)e0rRA}vzJ6;FZvR%vx%4eiS6clda9wd-1CB~'
    b'*WC37NQBWUZiFV)^((BNoBu;%04V@CFo2CIVYnN-;B-2y<EYWxb(e-jPUB$$_BvklI(q!6d)u#Im^mr`2>3JF#HQADWAJx5+c6cUXExC'
    b'?z$S}<9IZ<1T4!fFdJ5Q%ZAP}^1tZ326>QQ0xsAWF1^b{fZgFV_;})#E?PM_Me;emhHnpY20Hs~C4M%T(#aresjHc4HSdP&2_pe4(ez<'
    b'v^mc-urqin*^17JEN2yB%E-eV+zdr@GCAaK7Vu$c(tABAx6hX^J{EWMgUh33u;B(j=*%hj0QyI+9%Hs8I?_~&?=KQ-mwBwuN68Jie42^'
    b'CV~p2FLY#1zZb*e)kth~9oVfZoPTA<&h*=^X+;jySrw7nDAM?wx*FfO7!eWq5u%bUsXV^z`k4QELkhXMNA%*;jb>B#vZ{ABI1_f_9aD8'
    b'2>zw*}}So_%%Kqzp_)(!RNLWb)2kdD@^dvd?GwnEt}G>U{j-aLr9GdSxs+}*)ENT<Wg)OG$`1ci1y5#Z;@&_U`+2iOzQI5>0({JOhWH5'
    b'e??L;`lz|<0c?DK6T~J<Vh;;q>o70{vG}U=OM-}jinRRzlHdM<Cf}G|M3Tqsn}(Na#9K%b`Mv2C0{k}t-Xg-c3-A^J{^>NV)bCGYgj5{'
    b'BcNn+J=N|$H{Z=S<x*EpNG>d;`el{4d-B6v_?YSO$pb)(#-oT0Cd7OS>ws@P^_v0Mkx4|9QNSM(wW{*82{!jn@AkRNNg7oAa(7`Y+ud^'
    b'-ulzkj;oV<sGp)Li~4-?8_7!4NVEh%)`hV=e}*onvxF*$t=Fzc&qF6`oWlAg5MHaXY44u6sHsoCPU<(rE}tQiZ}YcmYd=KFih-d!wA7s'
    b'9l|*(^BS;Lj-h2|oQST2>}{N!MC!D@gxbmJB|xmP95{5o>zc0U_s?9iTVcWKzJnWRv(+q20n<BA)k%UoqK8R6FTJ1`X0}sW(RrFJ3e_?'
    b'@03ygh6)m$XqsQAyXCju&{-_Y{yZHx$`_d!#qcx4BUbiVPYm<MiFuY+)B}NyXbim@k}Nf$?X#AR-A-Zp4R7RgXr_${m=sk<F%AH!J~B2'
    b'3jyR9>r_UXhXFE5g@OqNZbrwrT@WWuh5mIrgccocqsEua5$8Eyau$)lPbO~><pWfnP3nZw;B6YoI+fg4P9+ymNoXL@JpD;%snv<2I6n)'
    b'Sg6502DHd|`?ZJB%oUxOQU@D=-2SO7t{w=5REJn%FLm`+&%$@&3to(*%QxK1c;(JaJf0K%Dk%><g#UrPPA0dHw9p=dJ7Z>&*h)Uu7DSB'
    b'?f2^zbZEKq(>hrM&h+ay-lt1?eZ53hb&hVt9RVEr26o<6@q_g$BfIm|0Ox+1}PGf`PA1nYe|5(bO$x@6Zwgl-b;YEQ9y?4;7}`9uXD9H'
    b'HHJ#dN{mf1H?joT2vaVwCpYImO;CqH-U#_cYEVB<{vXczrYRdB2P&?;{4VmGs>v#oGdZzr@SriwET&IW;}MuYs4_&+prGGLt`wJOt<yP'
    b'RinO;6FN%$^TN$lbhkb<5K)D@b@eD5>gYx*<_`WbW*ltwvjC{v%~g4xMbekgKZ}5NJA(DC%dX_Gf2Sw!f_#1v6GR_pE#7h<q&!HQc0d#'
    b'nLEeR$6GC#y&OZdktFF!Ve}|GnSOmgOxRx?m+otbT`-A*z44GZf^)wjgUs{B%qYBDHd@{%o)cF9Y!nBv;C^(8oi?!zQ{6D2i^B#CYA_N'
    b'wh(kd|8bqY5zd%f;Z<Xeg_;M_q`#H=_denaUu+H4+JT4X+OL{qQUdKUsVfXKY!hQ@)eK)OjtZb}vsPL{g@KM)hm_4APuf}O)M&C~`lKE'
    b'gCnpG*j>ck<=D$?w+WS>xcI~E^jD`|)&W%t|I!3xNjN>bvCLn^?YUUfhy9!m=DN$gBtuuni}RT%e)Rnb)ro!HxX(A;^cSg6FdFW$NE#c'
    b'7%gd)Nrv?_q@1vG+tr&s4DOf*5N~DY`7xCiZmfEywxOPNs2)!rcDUmAm>awB2?9sPT2|EPx_SuE3dl?XzFveGi{Dek@F}cF2dX!pp>86'
    b'=vswe+hVjfE(j~!s?uiqq*I@xfZ5tZ~~ugI7SvgUZN!=B<}T*+fxj5Z~PKV3ZuUd27YMwFqJGf`beBH530qN%=IPPjF{*~)RmrgKu{<^'
    b'tVX85rY|K)IyTu#6c!`8Fr5cz-_6J5E$A7z`h8nZh<D`M`=06>JbzYp{tP|u|3pOQ$Wl4k`4$x|Ja6xlPtG)++pdV0*<>!i*jO*UkAnL'
    b'%66$R`G#>82AmU4We&qf6X7*6WiDBloYoQ5roCulMJ_ILgPV9$y#=Q0qaGvOA6Ys7$VZIyza!2+2obRo5y}7fg^l7}O?ze&ej$@#S&x6'
    b'(+6Ew%7m1Ba^c=E!bmrcCM9@!5KW}BYf_U}A)&B=$rY1@vf)MA}4<+XTHrKUekArsqSU&70zAN`2uJ?71S_35hdRl?q@z!@zMWGeF7_^'
    b'$rz5^1nCaoMrD!lQ}9i8rbeA8LB4Qf`fTvp#1Q{;688AL&We+IUaL0WF-b;W1Nf&#mDxqixrA?1b?v?OtCf-L~QVT1St;lX%IOT7bFAf'
    b'ea=3eTfAO$zIwl%NJJJI`Wt}>6`%>)ErEC!TFU%=o_rA_h`Vp%(ifWQfv+s+t8<{&s$S$F7P>hpWz6fnhjo8Xoxd5k(++#!$E)K>GKx+'
    b'W`buc)_&hY;5}RMs|ioz_YwMje-e2VcpAY(f8WNFLc^gCXU9EOB)kB-DLI=&BR7x-&?E5i+fCB*_GB)dp67vdyawgJo19Ii<r~OzzFs0'
    b'irsHxHnNEf|w88JKm*&IS#{T~ve4Y$^e*X*PemJq(X2gfdK*;+LqWEFP^DBQcw^|7J+ARLWZhzsfz6Bp(b>Vvr`FB2~Z+Q$IL&wlDbPO'
    b'Fs$Ivl!3>`zq&@prj9sk>pU@R6~HFau`n`#XNnyr)D8X}<vYoygW@z!{u_3G)?z}zMUO7!LixyXvJbw#8#9&EHq3sqR#qOoP+7>Y)ltz'
    b'1Lc+7^p8FSQD*;GkZlIb0i!LQ37K%CRsPk2OQeVE*iOyTe{=FR_=}o%S+&x!q;2aM*Db5J!ol)ZuiLIm#U_M@6x{*il?uTvA+G>?|%TE'
    b'-!W!SCrUG93{miB_*XL&XTf{@)B1`MX9~iQCeJDQd(N-EG;W7FLjkxIPFe{v)EbUEOk1aWzKS^%UMxoFLRU?mz9*2mO0DH%F4@JWfkT2'
    b'az}Y_c}aO`xwE{iyu931Ug5I49Ij$liL2D*bd|ZvT`pHe1!S=T+*g3<3Q(&62+Q(p`C8`|@yGY{$KiYFkJ;PlkMA{Ob>GFc_V6bG-GAk'
    b'Ie7)b>%k%gSU@uS$uG{q*&%X}zk~et14(t^HU94l6AHK=+4}hJ$Z}EH$KI3?s=No|z0Nsf69iG1uzk~HY&*OK%2L8$OouF6qA<yptx)J'
    b'DmNI&9v7VNYf<azv3LpxAhFRUAAC+Kw_=6PH!z&*h8r8M8-nh2U(=P{a<7R}iFTw}LJSQ7z%Zm{KLo+oSinJlwR1=pDK+KlbYjEkmzr^'
    b'Gfv)UU#_{te0~YoCbU44*xK+hq$EkToda<37Oi1{t;<KKM*hTq6K~DuM5w*F)Wq-=}*_7LUm|*95|L%olt%KpH-+W-3jV4caPG!CGCF$'
    b'=acxZF08`H(5QV0#K?n8QDBR=KwzEfjT}xbyC_&Q^5wE$7EfruQJ)S9zm&+D0%W2T$&5l<tu%K=S^DCj|csD(2wqO&2UpemB}*OWc21q'
    b'?xf$-Yi_OalUmKaKQWGB#)@@|cCmi9LSELvb<?i{<FhhtLw<DAw2&d6Xx5*1F|E_zzbe$Vej(_Y>>c{Gx(%2;TzU+@ZK3an>x=-{yi@B'
    b'n6{K`NlXZjMW176y;01*o-EheHWN=g|7T24ntx-Te{K6|fox--f@m-!@0ygyrG{o+Yu<q{ERhq0ReWhvg27||BUz_7GxjJ&MG40jrey1'
    b'^|;gSq!XPb@!ZHFtf9zNZ=*{1v8vk^Xz!DkbEw!o(ca=2I9INam{JCM&xSw3cCK5%GR2(EX%BJ>e`6Z`>{j@-358w@G^ow^@s-I!O%W8'
    b'Hf^Un`Zr63bsHmEVKquQJtWzZy<F$x95^oUFM5*QEU)JTI=jhQ22Qw)G#h?JO`^w9gF3hUGIEtFcLv_T>ke^-%X@%{i~h(g6jx-ZGptT'
    b'sH4E;iM{$Bb2s#T)$Kg?Ot3X0k0wUw;Jf<+lN8gqYSNYFV?p=v%agazOOZPYjr=@LETklue-a!=DSdL_zFpXFZSo|jJhN5=y;8xOnW>B'
    b'PxN^P0k~#^o}65AfnmRfnF6Tauu;o|4fkr9ts29xwakZ_W+LJCL1O)G&HLvuf7crRYZUW_&hYps<}-tC-6-Zn-c6sM$NX%B;i*x~2O|t'
    b'?MlnA%8y*_Pd}ucGoyT;HoCsRz_FBWx+&**+9Ye>^F?9UzJ;Zg?#C6leHNPIs$>cXH_#Kp&*2bduT;iHopV4(`#kHZt_1na?pTsr0#5J'
    b'PCb=)piq<?;rCo7u`(AZs^mW@<ETtm!F7iSaW_6oX)Se`77$3t4fjjk^x-V(67%=-{=4Ki^ptSuum@dis~K5J;j3{&_!$qV^^j4lesQ('
    b'nx+0Oc!b`j?9I|JM(39ed?rr|rQ_X$_@|DQ%&&oziYfH&VKZ(jH2CDcwuyfOwBj16B*AR!Z%Zx+$%pbTOqZl(tjaP3cBTH&NO{X)mRFD'
    b'IE|4Wx9Bng;Fb}c1qop)`<A>%zBzVbLLd*<ONIO&0O5-a1@mm*{3+-gmwI|xVXq(T2xX<6Ha#>gnbSE!z*zMY2zlQr7*L9-JAvQ$b$cx'
    b';@uSgnBvDN-cA=06xWZQp%L(nbWuYS?PwiY@ZA(|r;9SKqaENQivM=fV0rM+YX#gw7q?qN?Tpi6U0lSpE7pIUM&+NIl-XZzr1FcGXO3@'
    b'e6yHd3ac#r9DBeSHF~5&f{62->JrwU&;QylddIhf23Hh`;1%5jnP%3qTe9Q98dRRo|O?1)6jTC=ar`{fZL*+M3&cuI9@x2Os8^x`KnfO'
    b'~YKW;_6eMImv(s(W&!}Wrl#R@y;>rsBRG(RwB$iI`wpU2dw?4F<|Ka*Uzk<xw?;&DB(bKxodF+_2f;=0^U@^6;rHSy>o`0!H}hffka=b'
    b'th@-c9Yh6@E7oyg-_l#ACBweVz9=_3G=zUz}y#e2+nWz58Vb_4Va98PxZa_)8W$|H!gld|wv%5n0x+pOR(Y0$+~$y7p_b><{s9j{5rh`'
    b'?A<K=BndYWWjI9g0Ie1&(ED%@Ly!X_hhkuAXk0;{UcfAFEFaxFV2Fm&w~HmsJ_p^38T7S>oE2G2Br>Emv6{|cV)phX2Ew1Q_uewS>z`T'
    b'SC{|caCP}#X2D;}V#l7RzQ4k>Jaze-^VIGCD2x2BvdI5APkq0NeOc_B$ReMguZ~a3S8opt*}Nfu%ZV3-T7*pm=5tQ+n#fl(t7e7T!uj6'
    b'$#R2#~Zw}H@{9o_&H#r<$Z*h?GHWjr5V;qD(3R^2`YF3<;ST-p~abULp+DeZ<5SSZqlr;udMdKW<F|U?ITzcLfpsTv$mJ3|j3bJ&$xN1'
    b'3F(Y!PeXl)3_!ga#h>1S9pJviS>N?jCbjRl2Vfem}SIkG$+CYxO-a#>o_7;N^UpSo~;Fy6=o>cWj-F6^7{2xP3Re(p9LbTRo19VadzAM'
    b'-+$pDwK^6m6_KRRGuV_o`_+><y8Y0Nvsut6mnX6_MsvF4))@u2WGhUlI&03pcAJIa?!KxK$;g0vDkV;6nT=i7t|e8B!|-NffH#)Z|iPQ'
    b'oZ3j0`MQ20MHWrU$0V>W#L$JxUuz{S{AA?6ysXCcs+2;;Pxy5t_gA<Z4S3Gfk0g}u(UC{1bT5DH1F0xFusxrMVnf%iPT{mRg)ll2Lwo;'
    b'3xu1w*ea$z7HkR!>f%jJt3XA@1wfL^5Df%o&GS@y1Kzn+xOGfm_S^*lFH1qTY96|5jRqQm&2^1ors{^GSh&7OeFG89217hBfvWG#^;G+'
    b'2f_827Owl;4y=!O9n(wU*)OsrY-oROIR`4xsM04iNSF&%+;a2P%@a^ntld<EDTfVn}unkNGB-=0|+s-0x*;WT<-s9nPo8p|~)+{Rfbex'
    b')}Z@#(3*W2vlYwX|hwfDA=ZSK?D)+BEw;$}PUjD0Dx?eC({Jo7d-XWso}aC0KX?m+Ir?KHlft$b8F$2Z&Z<rI^u8ydM~dxV_bzCPKvH2'
    b'ON*EuCSrsdL$DYOrCRX|F4{V&9W<*xKe>*(XTls-N9XT3>Txoo{b1B4v&<_T5pL(G)}1*WKYqwmH*jEU9lDb-EqgGWO|mi`(U>?E$B*u'
    b'eOs^#`wb&wXSO7f=hsMF@ZLSXU$PATm(aPQA;cewZ*NHK}+J1#=0qyI)-o!L8#WEx>e0!OrTs$NLc~3j5|2VnE<507#~DIde+j&F-0Vr'
    b'z|*3oQF_uE4lzYoWlRx?IErFX>^w|SxPgW`4Rx_W4%~!7bUq4jqzZ}#qaeYCcn;2kO%X5;&IJF0<t44H41{n^O%OAE^XK+snasUhvhDZ'
    b'EDBj12N0CB5+di{{&*l`*qwt=b=cA&&_<l#EeubXW{~Y>mN2_@MBho$k!RKNcnZEd5W<Gt#qE)<45@|*5sn6Ht$4&HIj;JrbzY%G@BL7'
    b'+iZJ_Ulr202!(jI0o|2mcOw^7?##rr6ciqE%|^(U5p4Na?5yx$V3_&!Web(H!^W^fPOj0R)Pe9xEd`ma^!TdkSYtv&TUhMfLbp}%-SCb'
    b'cl9*Z-M9zhy!uwV%QNFBJOX`wWp@H%?ujk-blm>x<8oMLOaP_4fqTm$IqY$GTh5V3qy(DTRKveVeoS->J}N=Vj7-{prV#zbW)<ug|3Gn'
    b'bY^b4;W#8EuG^1vbZm_G0XTR(u0h!Pm@mZ{&~+?>VL^(?g=LC>rM5={k#ndJ+U3!L(3%Ui~Evo3S?f+Z2oce4~@$EY-TZSznatQ=PC5X'
    b'_aOG5dV5vY$4HHUiTdLE3^&!!*hEdG{hd$!D_?4g`ctx8e>v5v%xf)Fe<RH>cEj(ej9<gDykoa~pSI)t)3?8oS@ajK5a@W#>Gl6FP)h*'
    b'<6ay3h000O8004nq6yc9MauomooI3yj6aWAK0000000000fPnx20044zZeM0;ZeeU+aB^>EX>4UKaCuNm0Rj{Q6aWAK2mk;8fnAXWIuV'
    b'2s004(B000&M0000000000004l2q!j=FX>N0LVQg$)W@&C=Y+rL|VQ^(GaCuNm0Rj{Q6aWAK2mk;8fn7STt4vuZ0078=000sI0000000'
    b'000004l2TqghkY-wU>Ghb$DZeeU+acg!ib8k>f0Rj{Q6aWAK2mk;8fnBy<FvN@o0012i000yK0000000000004l2<xT(qW@&C=Y+rV1b'
    b'9G^CUv6)5Z7y(mP)h*<6ay3h000O8004nqN!Bn(TqFPhIDY^D6951J0000000000fPte`003-hVrVm8W@&C=Y+r6~a&0biZ%|7G1^@s6'
    b'00jUA07(G=05Ez00000'
)


def scratch():
    scheduler = bool(os.environ.get("IFAB_AFS_HOME") or os.environ.get("IFAB_OUTPUT_DIR"))
    if not scheduler:
        return tempfile.TemporaryDirectory(prefix="h3-final-entry-")
    reserved = [Path(os.environ[k]).resolve() for k in ("IFAB_AFS_HOME","IFAB_OUTPUT_DIR") if os.environ.get(k)]
    def unescape(t):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1],8)), t)
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        a, b = line.split(" - ",1)
        fields = a.split()
        mounts.append((Path(unescape(fields[4])), Path(unescape(fields[3])), b.split()[0]))
    mounts.sort(key=lambda m:len(m[0].parts), reverse=True)
    local_fs = {"ext2","ext3","ext4","xfs","btrfs","zfs","tmpfs","ramfs","overlay"}
    candidates = [Path(os.environ[k]) for k in ("SLURM_TMPDIR","LOCAL_SCRATCH","IFAB_LOCAL_SCRATCH",
                  "IFAB_NODE_TMPDIR","TMPDIR") if os.environ.get(k)]
    candidates.extend([Path.cwd(), Path("/dev/shm"), Path("/tmp"), Path("/var/tmp")])
    for candidate in dict.fromkeys(candidates):
        location = candidate.resolve()
        mount = next((m for m in mounts if location.is_relative_to(m[0])),None)
        if not mount or mount[2] not in local_fs:
            continue
        physical = mount[1]/location.relative_to(mount[0])
        if any(location.is_relative_to(base) or physical.is_relative_to(base) for base in reserved):
            continue
        try:
            return tempfile.TemporaryDirectory(prefix="h3-final-entry-", dir=location)
        except OSError:
            continue
    raise OSError("No writable local filesystem for the final entry")


def unpack(root):
    blob = base64.b85decode(ARCHIVE)
    if hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Embedded final overlay checksum differs")
    with zipfile.ZipFile(io.BytesIO(blob)) as pack:
        if sorted(pack.namelist()) != sorted(MEMBERS):
            raise ValueError("Unexpected embedded overlay members")
        for name, expected in MEMBERS.items():
            data = pack.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Unexpected embedded file: " + name)
            with (root/name).open("xb") as stream:
                stream.write(data)


def main():
    # The inner CLI accepts positional account / mode arguments. Outer defaults
    # select this deployment's account even when both AFS package dirs exist.
    user_args = sys.argv[1:]
    if user_args[:1] == ["--inner"]:
        if len(user_args)>2 and user_args[1] not in ("--help","-h") and user_args[2]!=ACCOUNT:
            raise SystemExit("This entry belongs to " + ACCOUNT)
    elif "--team" not in user_args and not any(v.startswith("--team=") for v in user_args):
        user_args = ["--team", ACCOUNT, *user_args]
    else:
        for i,v in enumerate(user_args):
            if v == "--team" and (i+1 == len(user_args) or user_args[i+1]!=ACCOUNT) or (
                    v.startswith("--team=") and v.split("=",1)[1]!=ACCOUNT):
                raise SystemExit("This entry belongs to " + ACCOUNT)
    with scratch() as temp:
        root = Path(temp)
        unpack(root)
        entry = root/"run_final_profile.py"
        sys.argv = [str(entry),*user_args]
        runpy.run_path(str(entry),run_name="__main__")


if __name__ == "__main__":
    main()
