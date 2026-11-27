d <- read.csv("benchmarks/results.csv")
p <- read.csv("benchmarks/performance.csv")
draw <- function(file, x, title, ylabel) {
  svg(file, width=8, height=4.5, family="sans")
  par(mar=c(7,5,3,1))
  barplot(x, names.arg=gsub("_"," ",names(x)), las=2, cex.names=.78,
          col="#32689b", border=NA, ylab=ylabel, main=title)
  dev.off()
}
a <- subset(d,shape=="humped" & pillars==5)
draw("docs/forward-error.svg", setNames(a$forward_rmse_bp,a$method),
     "Forward-rate errors on a five-pillar humped curve","Interval forward RMSE (bp)")
b <- subset(p,operation=="instantaneous_forward")
draw("docs/runtime.svg",setNames(b$median_ms,b$method),
     "Instantaneous forwards at 1,000 maturities","Median evaluation time (ms)")
