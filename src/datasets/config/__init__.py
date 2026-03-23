from .regression   import Reg1D_cos, Reg1D_sin
from .laplace      import Laplace1D_cos, Laplace1D_sin, Laplace2D_cos
from .oscillator   import Oscillator1D
from .blackscholes import (BlackScholes_EuroCall, BlackScholes_EuroCall_Sparse,
                           BlackScholes_VolCalib, BlackScholes_LocalVol,
                           BlackScholes_RealMarket, BlackScholes_AmericanPut,
                           BlackScholes_AmericanCall_Real,
                           TwoAsset_ExchangeCall, TwoAsset_ExchangeCallInv,
                           TwoAsset_RealMarketExchange, TwoAsset_RealMarketExchangeInv)
