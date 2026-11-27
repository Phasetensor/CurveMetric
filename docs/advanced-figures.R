d <- read.csv("benchmarks/advanced.csv")
png("docs/advanced-figures.png",width=2400,height=3200,res=180)
par(mfrow=c(5,3),mar=c(4,4,3,1),cex.main=.86,cex.axis=.75)
spec <- list(c("Spectrum","index","singular value"),c("Condition number","exponent","log10 condition"),
 c("Quote sensitivity","pillar","output"),c("Parameter covariance","pillar","pillar"),
 c("Scenario zero rates","years","decimal rate"),c("MC convergence","draws","PV mean SE"),
 c("PCA loadings","years","loading"),c("Explained variance","component","fraction"),
 c("Historical scores","observation","score"),c("Pricing attribution","years","PV change"),
 c("Key rate DV01","years","PV per bp"),c("Stress scenarios","years","bp"),
 c("Interpolation diagnostics","subdivisions","absolute error"),c("MC versus delta","quote SD","SD ratio"),
 c("Simulation failures","quote SD","fraction"))
for(s in spec) {
 a <- subset(d,metric==s[1]); groups <- split(a,a$series)
 if(s[1] %in% c("Quote sensitivity","Parameter covariance")) {
   tab <- xtabs(value ~ x+series,a)
   image(as.numeric(rownames(tab)),as.numeric(colnames(tab)),tab,col=hcl.colors(24,"Blue-Red 3"),
         xlab=s[2],ylab=s[3],main=s[1]); next
 }
 plot(range(a$x),range(a$value),type="n",xlab=s[2],ylab=s[3],main=s[1])
 colors <- hcl.colors(max(3,length(groups)),"Dark 3")
 for(i in seq_along(groups)){g<-groups[[i]];lines(g$x,g$value,col=colors[i],type="o",pch=16,cex=.35)}
 if(length(groups)>1 && length(groups)<6) legend("topright",names(groups),col=colors,lty=1,bty="n",cex=.63)
}
dev.off()
