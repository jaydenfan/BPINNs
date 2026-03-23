import datasets   as data
import equations  as eq

def switch_dataset(problem, case_name):
    match problem:
        case "Regression":
            match case_name:
                case "cos": return data.Reg1D_cos()
                case "sin": return data.Reg1D_sin()
                case _ :  raise Exception("This case test does not exist!")
        case "Laplace1D":
            match case_name:
                case "cos": return data.Laplace1D_cos()
                case "sin": return data.Laplace1D_sin()
                case _ :  raise Exception("This case test does not exist!")
        case "Oscillator":
            match case_name:
                case "sin": return data.Oscillator1D()
                case _ :  raise Exception("This case test does not exist!")
        case "Laplace2D":
            match case_name:
                case "cos": return data.Laplace2D_cos()
                case _ :  raise Exception("This case test does not exist!")
        case "BlackScholes":
            match case_name:
                case "call":   return data.BlackScholes_EuroCall()
                case "sparse": return data.BlackScholes_EuroCall_Sparse()
                case _ :  raise Exception("This case test does not exist!")
        case "BlackScholesInv":
            match case_name:
                case "volcalib": return data.BlackScholes_VolCalib()
                case "localvol": return data.BlackScholes_LocalVol()
                case "realmarket": return data.BlackScholes_RealMarket()
                case _ :  raise Exception("This case test does not exist!")
        case "BlackScholesAmerican":
            match case_name:
                case "americanput":  return data.BlackScholes_AmericanPut()
                case "americanreal": return data.BlackScholes_AmericanCall_Real()
                case _ :  raise Exception("This case test does not exist!")
        case "TwoAssetExchange":
            match case_name:
                case "exchange2d":  return data.TwoAsset_ExchangeCall()
                case "realmarket":  return data.TwoAsset_RealMarketExchange()
                case _ :  raise Exception("This case test does not exist!")
        case "TwoAssetExchangeInv":
            match case_name:
                case "exchange2dinv":  return data.TwoAsset_ExchangeCallInv()
                case "realmarketinv": return data.TwoAsset_RealMarketExchangeInv()
                case _ :  raise Exception("This case test does not exist!")
        case _ : raise Exception(f"This dataset configuration does not exist: {problem}")

def switch_equation(equation):
    match equation:
        case "Regression":      return eq.Regression
        case "Laplace1D":       return eq.Laplace
        case "Laplace2D":       return eq.Laplace
        case "Oscillator":      return eq.Oscillator
        case "BlackScholes":    return eq.BlackScholes
        case "BlackScholesInv": return eq.BlackScholesInverse
        case "BlackScholesAmerican": return eq.BlackScholesAmericanForward
        case "TwoAssetExchange":    return eq.TwoAssetExchangeForward
        case "TwoAssetExchangeInv": return eq.TwoAssetExchangeInverse
        case _ : raise Exception(f"This equation does not exist: {equation}")

def switch_configuration(name, test_mode=False):
    test_cases = [None]
    best_cases = [None, "ADAM_lap_2d", "ADAM_pde_osc", "ADAM_reg_osc", "ADAM_reg_cos", "HMC_lap_cos",
                "HMC_lap_sin", "HMC_pde_osc", "HMC_reg_cos", "HMC_reg_sin", "SVGD_reg_cos", "VI_reg_cos",
                "HMC_bs_call", "HMC_bs_inv", "ADAM_bs_call", "SVGD_bs_inv", "HMC_bs_real",
                "ADAM_bs_american", "ADAM_bs_american_real",
                "HMC_2asset_fwd", "HMC_2asset_inv",
                "ADAM_2asset_fwd",
                "HMC_2asset_real_fwd", "HMC_2asset_real_inv"]

    config_folder = "test_models/" if test_mode else "best_models/"
    config_list   =  test_cases    if test_mode else  best_cases
    config_file   = config_list[name] if type(name) == int else name

    return config_folder + config_file