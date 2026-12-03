function dot_continuous
here=fileparts(mfilename('fullpath')); addpath(fullfile(here,'..','..','matlab'));
old=pwd; cd(here); restore=onCleanup(@()cd(old));
b=linspace(0,.8e9,30)'; D=logspace(log10(.05e-9),log10(14e-9),256)'; snrs=[30 80 200 500];
f=fopen('inputs.bin','r','ieee-le'); assert(f>=0); c=onCleanup(@()fclose(f));
data=fread(f,[240,48],'double=>double'); assert(isequal(size(data),[240,48]) && isempty(fread(f,1)));
bh=(b(1:end-1)+b(2:end))/2; KH=exp(-bh*D'); L=log(D);
pdf=@(cn,w) exp(-.5*(log(D/cn)/w).^2);
nm=@(p) p/sum(p);
shapes=[nm(pdf(3e-9,.12)),nm(pdf(3e-9,.38)),.83*nm(pdf(3e-9,.21))+.17*nm(pdf(4.5e-9,.12))];
amp=[.56,.74,.9,1,.96,.79,.64,.53]; mask=D>=3e-9*exp(.27);
sd=@(p) sqrt(sum(p.*(L-sum(L.*p)).^2));
for i=0:47
    fn=sprintf('mf%02d.json',i); if isfile(fn), continue; end
    Y=reshape(data(:,i+1),30,8); sigma=1/snrs(mod(floor(i/4),4)+1);
    try
        [X,Dout,j]=TRAIn_DOSY_MF_Signed(Y,b,D,struct('r_max',4,'sigma',sigma));
        out=struct('D_grid',Dout,'X',X,'selected_rank',j.selected_rank,'success',j.success,'num',j.numerical_converged,'compat',j.model_compatible,'exit_reason',j.exit_reason);
        assert(all(isfinite(X),'all')&&all(X>=0,'all')&&sum(X,'all')>0&&isequal(D,Dout(:)));
        ref=shapes(:,floor(i/16)+1); est=nm(sum(X,2)); err=KH*(X-ref*amp); dif=cumsum(est-ref);
        out.w1=sum(abs(dif(1:end-1)).*diff(L)); out.width_signed=sd(est)-sd(ref); out.tail_true=sum(ref(mask)); out.tail_signed=sum(est(mask))-out.tail_true; out.pred_rmse_sigma=sqrt(mean(err.^2,'all'))/sigma;
        fprintf('%02d rank=%d num=%d status=%s\n',i,j.selected_rank,j.numerical_converged,j.exit_reason);
    catch e
        out=struct('error',e.message); fprintf('%02d ERROR %s\n',i,e.message);
    end
    t=[fn,'.tmp']; h=fopen(t,'w'); assert(h>=0); fprintf(h,'%s',jsonencode(out)); fclose(h); movefile(t,fn);
end
disp('PILOT_COMPLETE');
end
