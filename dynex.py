import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pandas_datareader.data as web
from pyqubo import Array, Constraint, Placeholder
import dynex
import datetime
import seaborn as sns

plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (12, 6)
symbols = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'META', 'NVDA', 'TSLA', 'INTC', 'AMD', 'IBM']
end_date = datetime.datetime.now()
start_date = end_date - datetime.timedelta(days=2 * 365)

def fetch_stock_data(symbols, start_date, end_date):
    close_prices = pd.DataFrame()
    for symbol in symbols:
        df = web.DataReader(symbol, 'stooq', start_date, end_date)
        df = df.sort_index()
        close_prices[symbol] = df['Close']
    daily_returns = close_prices.pct_change().dropna()
    return close_prices, daily_returns

close_prices, daily_returns = fetch_stock_data(symbols, start_date, end_date)
print("Daily Returns:")
print(daily_returns.head())
expected_returns = daily_returns.mean() * 252  
print("\nAnnualized Expected Returns:")
print(expected_returns)
cov_matrix = daily_returns.cov() * 252  # annualized covariance
print("\nCovariance Matrix:")
print(cov_matrix)
plt.figure(figsize=(10, 8))
correlation_matrix = daily_returns.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Stock Return Correlation Matrix')
plt.tight_layout()
plt.show()
normalized_prices = close_prices / close_prices.iloc[0]
plt.figure(figsize=(12, 6))
normalized_prices.plot()
plt.title('Normalized Stock Prices')
plt.xlabel('Date')
plt.ylabel('Normalized Price')
plt.legend(loc='upper left', frameon=True)
plt.grid(True)
plt.tight_layout()
plt.show()
k = 3
lambda_param = 0.5  # risk aversion parameter (0 = maximize returns only, 1 = minimize risk only)
penalty_strength = 0.20 

negative_returns = -expected_returns.values

n = len(symbols)
x = Array.create('x', shape=n, vartype='BINARY')
risk_term = 0

# [Here you need to construct the linear/quadratic terms we mentioned above :D, please try your best and NEVER use ChatGPT (I see you :P)]
# [the output of this quadratic terms should be named risk_term so you can proceed forward]
# [the output of the linear terms should be return_term]


constraint_term = Constraint(sum(x) - k, label='num_stocks')

# combine
H = risk_term + return_term + penalty_strength * constraint_term

model = H.compile()
bqm = model.to_bqm()

dnxMODEL = dynex.BQM(bqm)
sampler = dynex.DynexSampler(dnxMODEL, mainnet=True, description="Dynex SDK Job", bnb=False)
sampleset = sampler.sample(num_reads=1000, annealing_time=100, debugging=False, is_cluster=True, shots=1)
solution = sampleset.first.sample
energy = sampleset.first.energy
print(f"Solution found: {solution}")

selected_stocks = []
portfolio_returns = 0
portfolio_risk = 0
weights = np.zeros(n)

# [here I want you to try to decode that solution please]
# [this is a standard python skills so what you need is to decode the qubits state from solution and get their weights]

portfolio_returns = np.dot(weights, expected_returns.values)
portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix.values, weights)))
sharpe_ratio = portfolio_returns / portfolio_risk

print(f"Portfolio Statistics:")
print(f"Expected Annual Return: {portfolio_returns:.4f} ({portfolio_returns*100:.2f}%)")
print(f"Expected Annual Risk: {portfolio_risk:.4f} ({portfolio_risk*100:.2f}%)")
print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
portfolio_weights = pd.Series(weights, index=symbols)
selected_weights = portfolio_weights[portfolio_weights > 0]

plt.figure(figsize=(10, 6))
selected_weights.plot(kind='bar')
plt.title('Optimal Portfolio Allocation')
plt.xlabel('Stocks')
plt.ylabel('Weight')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))

plt.scatter((cov_matrix.values.diagonal() ** 0.5), expected_returns.values, 
            s=100, label='Individual Stocks')

for i, symbol in enumerate(symbols):
    plt.annotate(symbol, 
                 ((cov_matrix.values.diagonal() ** 0.5)[i], expected_returns.values[i]),
                 xytext=(5, 5), textcoords='offset points')

plt.scatter(portfolio_risk, portfolio_returns, 
            s=300, color='red', marker='*', label='Optimal Portfolio')

plt.grid(True)
plt.xlabel('Annual Risk (Standard Deviation)')
plt.ylabel('Annual Expected Return')
plt.title('Risk-Return Profile of Stocks and Optimal Portfolio')
plt.legend()
plt.tight_layout()
plt.show()
selected_symbols = selected_weights.index.tolist()
normalized_weights = selected_weights / selected_weights.sum()
portfolio_prices = close_prices[selected_symbols].dot(normalized_weights)
plt.figure(figsize=(12, 6))
portfolio_prices.plot(label='Portfolio')
plt.title('Historical Performance of the Optimal Portfolio')
plt.xlabel('Date')
plt.ylabel('Portfolio Value (Starting at 1)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
