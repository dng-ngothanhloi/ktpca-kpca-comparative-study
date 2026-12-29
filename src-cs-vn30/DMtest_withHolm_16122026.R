# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to perform the Diebold-Mariano test with Holm correction for the VN30 KTPCA-LSTM case-study.
############################################################
# DIEBOLD-MARIANO TEST
# SO SANH DO CHINH XAC DU BAO CUA 6 MO HINH
############################################################

# 1. Cai dat va nap thu vien
# Chi can cai dat mot lan
# install.packages("forecast")
# install.packages("readxl")

library(forecast)
library(readxl)

# 2. Thiet lap thu muc (canonical rebuild: 06_BUILD_LSTMF_AND_DM.R)
script_dir <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) {
    return(dirname(normalizePath(sub("^--file=", "", f[[1]]))))
  }
  if (length(sys.frames()) && !is.null(sys.frames()[[1]]$ofile)) {
    return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
  }
  getwd()
})()
setwd(script_dir)

# 3. Doc du lieu Excel
dt <- read_xlsx("LSTMF.xlsx", sheet = 1)

# Kiem tra du lieu
head(dt)
str(dt)

# 4. Chuyen du lieu sang ma tran so
df <- as.data.frame(dt)

# Kiem tra so cot
if (ncol(df) < 7) {
  stop("Du lieu phai co it nhat 7 cot")
}

# Lay 7 cot dau tien
df <- df[, 1:7]

# Chuyen sang numeric
df[] <- lapply(df, function(x) {
  as.numeric(as.character(x))
})

# Loai bo dong co gia tri thieu
df <- na.omit(df)

# Kiem tra so quan sat
if (nrow(df) < 3) {
  stop("Khong du so quan sat de thuc hien DM test")
}

# 5. Gia tri thuc te
y_true <- as.numeric(df[[1]])

# 6. Gia tri du bao cua 6 mo hinh
y_pred <- as.matrix(df[, 2:7])

# 7. Tinh sai so du bao
# Luu y: KHONG binh phuong sai so o buoc nay

errors <- sweep(y_pred, 1, y_true, FUN = "-")

# Kiem tra sai so
head(errors)

# 8. Khoi tao ket qua
pairs <- c()
dm_stats <- c()
p_values <- c()

# 9. Kiem dinh DM cho tung cap mo hinh
for (i in 1:5) {
  
  for (j in (i+1):6) {
    
    e1 <- errors[, i]
    e2 <- errors[, j]
    
    # Diebold-Mariano test
    test <- tryCatch(
      dm.test(
        e1,
        e2,
        alternative = "two.sided",
        h = 1,
        power = 2,
        varestimator = "bartlett"
      ),
      error = function(e) NULL
    )
    
    # Luu ten cap mo hinh
    pairs <- c(
      pairs,
      paste0("Model ", i, " vs Model ", j)
    )
    
    if (is.null(test)) {
      
      dm_stats <- c(dm_stats, NA_real_)
      p_values <- c(p_values, NA_real_)
      
    } else {
      
      dm_stats <- c(
        dm_stats,
        as.numeric(test$statistic)
      )
      
      p_values <- c(
        p_values,
        test$p.value
      )
    }
  }
}

# 10. Dieu chinh p-value bang Holm
p_adj <- p.adjust(
  p_values,
  method = "holm"
)

# 11. Tao bang ket qua
results <- data.frame(
  Pair = pairs,
  DM_stat = dm_stats,
  Raw_p = p_values,
  Corrected_p = p_adj,
  Significant = p_adj < 0.05
)

# 12. In ket qua
print(results)

# 13. Luu ket qua ra CSV
write.csv(
  results,
  file = "Holm_DMtest_LSTM.csv",
  row.names = FALSE
)

############################################################
# KET THUC
############################################################