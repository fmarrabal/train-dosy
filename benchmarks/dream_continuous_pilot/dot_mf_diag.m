function dot_mf_diag
here=fileparts(mfilename('fullpath')); addpath(fullfile(here,'..','..','matlab'));
oldcwd=pwd; cd(here); restore=onCleanup(@()cd(oldcwd));
b=linspace(0,.8e9,30)'; D=logspace(log10(.05e-9),log10(14e-9),256)'; snrs=[30 80 200 500];
K=exp(-b*D'); kb=exp(-((b(1:end-1)+b(2:end))/2)*D'); L=log(D);
f=fopen('inputs.bin','r','ieee-le'); assert(f>=0); c=onCleanup(@()fclose(f));
old=fread(f,[240,48],'double=>double'); assert(isequal(size(old),[240,48]));
pdf=@(cn,w) exp(-.5*(log(D/cn)/w).^2); normp=@(p) p/sum(p);
shapes=[normp(pdf(3e-9,.12)),normp(pdf(3e-9,.38)),.83*normp(pdf(3e-9,.21))+.17*normp(pdf(4.5e-9,.12))];
amp=[.56,.74,.9,1,.96,.79,.64,.53]; mask=D>=3e-9*exp(.27);
sd=@(p) sqrt(sum(p.*(L-sum(L.*p)).^2));
for cohort=0:1
 for i=0:47
    fn=sprintf('diag_%d_%02d.json',cohort,i); if isfile(fn), continue; end
    g=floor(i/16)+1; snr=snrs(mod(floor(i/4),4)+1); sigma=1/snr;
    p0=shapes(:,g); truth=p0*amp;
    if cohort==0, Y=reshape(old(:,i+1),30,8);
    else, rng(202612041+i,'twister'); Y=K*truth+sigma*randn(30,8); end
    try
        [X,~,j]=TRAIn_DOSY_MF_Signed(Y,b,D,struct('r_max',4,'sigma',sigma));
        S=j.S; A=j.A; assert(~isempty(S)&&all(S>=0,'all')&&all(A>=0,'all'));
        R=Y-K*S*A; f0=sum(R.^2,'all'); fs=f0; x=X;
        for sweep=1:3
          Q=K*S;
          for n=1:size(Y,2), A(:,n)=trainmf.nnls(Q,Y(:,n)); end
          for h=1:size(S,2)
             a=A(h,:); den=a*a'; if den==0, continue; end
             R=Y-K*S*A+(K*S(:,h))*a;
             z=trainmf.nnls(K,R*a'/den); mass=sum(z);
             if mass>0, S(:,h)=z/mass; A(h,:)=mass*a; end
          end
          X=S*A; R=Y-K*X; fs=sum(R.^2,'all');
          assert(fs<=f0+1e-10);
        end
        a=normp(sum(x,2)); z=normp(sum(X,2)); e1=kb*(x-truth); e2=kb*(X-truth);
        w=cumsum(a-p0); w2=cumsum(z-p0);
        out=struct('i',i,'cohort',cohort,'profile',g,'snr',snr,'rank',j.selected_rank,'num',j.numerical_converged,'compat',j.model_compatible,'exit',j.exit_reason,'sse_gain',1-fs/f0,'sse_gain_chi2',(f0-fs)/sigma^2,'width',sd(a),'width_after',sd(z),'width_true',sd(p0),'tail',sum(a(mask)),'tail_after',sum(z(mask)),'tail_true',sum(p0(mask)),'w1',sum(abs(w(1:end-1)).*diff(L)),'w1_after',sum(abs(w2(1:end-1)).*diff(L)),'pred',sqrt(mean(e1.^2,'all'))/sigma,'pred_after',sqrt(mean(e2.^2,'all'))/sigma);
    catch e
        out=struct('i',i,'cohort',cohort,'error',e.message);
    end
    t=[fn,'.tmp']; h=fopen(t,'w'); assert(h>=0); fprintf(h,'%s',jsonencode(out)); fclose(h); movefile(t,fn);
    if mod(i+1,12)==0, fprintf('COHORT=%d COUNT=%d\n',cohort,i+1); end
 end
end
disp('DIAG_COMPLETE');
end
