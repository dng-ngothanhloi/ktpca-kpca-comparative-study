# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to setup the KTPCA model for the VN30 dataset.
############################################################
# KTPCA - LSTM FORECASTING FRAMEWORK
#
# PART 1
# READ DATA
# TRAIN/VALIDATION/TEST SPLIT
# KTPCA DIMENSION REDUCTION
############################################################

if (!exists("CS_CONFIG_LOCKED") || !isTRUE(CS_CONFIG_LOCKED)) {
  rm(list = ls())
  gc()
}

############################################################
# PACKAGES AND CONFIG
############################################################

if (!exists("CS_CONFIG_LOCKED") || !isTRUE(CS_CONFIG_LOCKED) ||
    !exists("cs_resolve_sigma", mode = "function")) {
  src_cs <- local({
    args <- commandArgs(trailingOnly = FALSE)
    f <- grep("^--file=", args, value = TRUE)
    if (length(f)) {
      return(dirname(normalizePath(sub("^--file=", "", f[[1]]))))
    }
    if (length(sys.frames()) && !is.null(sys.frames()[[1]]$ofile)) {
      return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
    }
    getwd()
  })
  source(file.path(src_cs, "config_cs.R"), local = FALSE)
}

library(readxl)
library(openxlsx)
library(kernlab)

set.seed(BASE_SEED)
cs_ensure_kernel_dir()

############################################################
# READ DATA
############################################################

raw <- cs_read_vn30(DATA_PATH, TARGET_COL)

cat("\n")
cat("Data loaded successfully\n")
cat("Workbook :", raw$path, "\n")
cat("DATA_FILE :", DATA_FILE, "\n")
cat("Target    :", raw$target_col, "\n")
cat("Observations :", raw$n_obs, "\n")
cat("Features  :", raw$p, "\n")
if (isTRUE(SIGMA_LOCK) && !grepl("^VN30\\.xlsx$", DATA_FILE, ignore.case = TRUE)) {
  warning(
    "SIGMA_LOCK=TRUE uses VN30 locked bandwidths on DATA_FILE=", DATA_FILE,
    ". Set SIGMA_LOCK=FALSE for DJI/SP500 (RULE 1).",
    call. = FALSE
  )
}

############################################################
# DEFINE Y AND X
# Y: simple returns of TARGET_COL.
# X: original features; drop row 1 only to align with Y.
# Sigma RULE (1) uses all original X rows (before that drop).
############################################################

Y <- diff(raw$y_price) / head(raw$y_price, -1)
X_raw <- raw$x_raw
SIGMA_KERNEL <- cs_resolve_sigma(X_raw, KERNEL_ID, SIGMA_LOCK)
RHO2_RULE1 <- cs_rho2_rule1(X_raw)
X <- X_raw[-1, , drop = FALSE]

# Kiem tra
cat("Number of X observations:", nrow(X), "\n")
cat("Number of Y observations:", length(Y), "\n")

stopifnot(
  nrow(X) == length(Y),
  all(is.finite(X)),
  all(is.finite(Y))
)


n <- nrow(X)

p <- ncol(X)

############################################################
# SPLIT DATA
############################################################

n_tr <- floor(SPLIT_TRAIN * n)

n_val <- floor(SPLIT_VAL * n)

n_test <- n - n_tr - n_val

cat("\n")
cat("Training Size :",n_tr,"\n")
cat("Validation Size :",n_val,"\n")
cat("Test Size :",n_test,"\n")

############################################################
# TRAIN
############################################################

X_tr <- X[1:n_tr,]

Y_tr <- Y[1:n_tr]

############################################################
# VALIDATION
############################################################

X_val <-
  X[(n_tr+1):(n_tr+n_val),]

Y_val <-
  Y[(n_tr+1):(n_tr+n_val)]

############################################################
# TEST
############################################################

X_test <-
  X[(n_tr+n_val+1):n,]

Y_test <-
  Y[(n_tr+n_val+1):n]

############################################################
# TRAIN MEAN
############################################################

mu_tr <- colMeans(X_tr)

############################################################
# CENTER TRAINING DATA
############################################################

X_tr_centered <-
  sweep(
    X_tr,
    2,
    mu_tr,
    "-"
  )

############################################################
# KTPCA
############################################################

cat("\n")
cat("Running KTPCA...\n")
cat("Kernel :", KERNEL_ID, "\n")
cat("Sigma lock :", SIGMA_LOCK, "\n")
cat("Sigma :", cs_sigma_label(KERNEL_ID, SIGMA_KERNEL), "\n")
cat("RULE (1) rho2 (90% original X) :", RHO2_RULE1, "\n")
cat("Artifact dir :", KERNEL_DIR, "\n")

td <- t(X_tr_centered)
Ga <- cs_kernel_object(KERNEL_ID, SIGMA_KERNEL)
K <- kernelMatrix(Ga, td)

############################################################
# EIGEN DECOMPOSITION
############################################################


Eig <- eigen(K)

eig_values <- Eig$values

V <- Eig$vectors

############################################################
# SELECT d
############################################################

cum_ratio <-
  cumsum(eig_values)/
  sum(eig_values)

d <-
  which(
    cum_ratio >=
      VAR_THRESHOLD
  )[1]

cat("\n")
cat("Selected d =",d,"\n")

############################################################
# REDUCED TRAIN FACTORS
############################################################

Vd <- V[,1:d]

F_tr <-
  X_tr_centered %*% Vd

############################################################
# SAVE KTPCA RESULTS
############################################################

write.xlsx(
  
  list(
    
    Eigenvectors =
      as.data.frame(V),
    
    PrincipalComponents =
      as.data.frame(F_tr),
    
    Eigenvalues =
      data.frame(
        Eigenvalue =
          eig_values
      ),
    
    CumRatio =
      data.frame(
        CumRatio =
          cum_ratio
      )
    
  ),
  
  file =
    file.path(
      KERNEL_DIR,
      CS_ARTIFACT_FILES$reduced
    ),
  
  overwrite = TRUE
  
)

############################################################
# SAVE EIGEN INFORMATION
############################################################

write.csv(
  
  data.frame(
    
    Eigenvalue =
      eig_values,
    
    CumRatio =
      cum_ratio
    
  ),
  
  file =
    file.path(
      KERNEL_DIR,
      CS_ARTIFACT_FILES$eigenvalues
    ),
  
  row.names = FALSE
  
)

############################################################
# SAVE OBJECTS
############################################################

saveRDS(
  list(
    X_tr = X_tr,
    Y_tr = Y_tr,
    X_val = X_val,
    Y_val = Y_val,
    X_test = X_test,
    Y_test = Y_test,
    mu_tr = mu_tr,
    V = V,
    Vd = Vd,
    d = d,
    F_tr = F_tr,
    KernelId = KERNEL_ID,
    Sigma = SIGMA_KERNEL,
    SigmaLabel = cs_sigma_label(KERNEL_ID, SIGMA_KERNEL),
    SigmaLock = isTRUE(SIGMA_LOCK),
    Rho2Rule1 = RHO2_RULE1,
    VAR_THRESHOLD = VAR_THRESHOLD
  ),
  file = file.path(KERNEL_DIR, CS_ARTIFACT_FILES$objects)
)

cat("\n")
cat("KTPCA completed\n")
cat("Results saved in", KERNEL_DIR, "\n")

