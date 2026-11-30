import {BrowserRouter, Routes, Route } from 'react-router-dom'
import Layout from './components/ui/layout/layout'
import Home from './pages/Home'
import Overview from './pages/Overview'
import Impact from './pages/Impact'
import TwoDMap from './pages/TwoDMap'
import PCA from './pages/PCA'
import Simulation from './pages/Simulation'
import Summary from './pages/Summary'
import ChatWidget from './components/chatbot/ChatWidget'  



function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path='/' element={<Layout />}>
            <Route path='/' element={<Home />} />
            <Route path='/overview' element={<Overview />} />
            <Route path='/impact' element={<Impact />} />
            <Route path='/twodmap' element={<TwoDMap />} />
            <Route path='/pca' element={<PCA />} />
            <Route path='/simulation' element={<Simulation />} />
            <Route path='/summary' element={<Summary />} />
        </Route>
      </Routes>
      <ChatWidget />
    </BrowserRouter>
  )
}

export default App
