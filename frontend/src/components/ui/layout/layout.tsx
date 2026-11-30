import {NavLink, Outlet} from "react-router-dom"

const tabs = [
    {path: '/', label: '(1)データ読み込み'},
    {path: '/overview', label: '(2)現状把握'},
    {path: '/pca', label: '(3)主成分分析'},
    {path: '/impact', label: '(4)重回帰分析'},
    {path: '/twodmap', label: '(5)4象限分析'},
    {path: '/simulation', label: '(6)シミュレーション'},
    {path: '/summary', label: '(7)まとめ'}
]

export default function Layout() {
    return (
        <div className="min-h-screen bg-background">
            <header className="border-b px-6 py-3">
                <h1 className="text-xl font-semibold">人口減少等対策ツール</h1>
            </header>
            <nav className="border-b px-6 flex gap-1">
                {tabs.map(tab => (
                    <NavLink 
                    key={tab.path} 
                    to={tab.path} 
                    end
                    className={({isActive}) =>
                        `px-4 py-2 text-sm font-medium boarder-b-2 transition-colors ${
                            isActive ? 
                            'border-[#e36209] text-[#e36209]' 
                            : 'border-transparent text-muted-foreground hover:text-foreground'
                        }`
                    }
                    >
                        {tab.label}
                    </NavLink>
                ))}
            </nav>
            <main className="p-6 pb-24">
                <Outlet />
            </main>
        </div>
    )
}
