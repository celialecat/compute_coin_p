# ComputeCoin Frontend

A React + TypeScript + Vite dashboard for the ComputeCoin protocol.

## Data modes

The UI supports two interchangeable data modes, selected with `VITE_DATA_MODE`:

- `mock` (default): fully in-memory, no backend or chain required
- `chain`: reads macro and agent state from the FastAPI backend and uses ethers for wallet/balance connection

## Environment variables

- `VITE_DATA_MODE=mock|chain`
- `VITE_API_URL=http://localhost:8000`
- `VITE_RPC_URL=http://localhost:8545`
- `VITE_CC_ADDRESS=0x...`
- `VITE_MARKETPLACE_ADDRESS=0x...`
- `VITE_CREDIT_ADDRESS=0x...`
- `VITE_AGENT_ADDRESSES=0x...,0x...,0x...`

If no chain values are provided, the app still runs in mock mode and remains fully demoable.
