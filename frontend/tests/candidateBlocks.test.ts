import { test } from 'node:test'
import assert from 'node:assert/strict'
import { rankCandidateBlocks, calculateVisibleHeight, findTiedCandidatePair, promoteCandidateBlock, type RegisteredAnalysisBlock } from '../src/lib/candidateBlocks.ts'

function registeredBlock(overrides: Partial<RegisteredAnalysisBlock> & { id: string }): RegisteredAnalysisBlock {
    return { name: overrides.id, conditions: {}, isOpen: true, isModal: false, visibleHeight: 100, registrationOrder: 0, ...overrides }
}
const small = registeredBlock({ id: '小', visibleHeight: 100, registrationOrder: 1 })
const large = registeredBlock({ id: '大', visibleHeight: 300 })
test('操作したブロックが見えていれば高さによらず先頭になる', () => {
    assert.deepEqual(rankCandidateBlocks([large, small], small.id).map(b => [b.id, b.reason]), [['小', 'operated'], ['大', 'visible']])
})
test('操作したブロックが画面外なら高さ順で全件visibleになる', () => {
    assert.deepEqual(rankCandidateBlocks([small, large, registeredBlock({ id: '外', visibleHeight: 0 })], '外').map(b => [b.id, b.reason]), [['大', 'visible'], ['小', 'visible']])
})
test('高さが同じなら登録順で並ぶ', () => assert.equal(rankCandidateBlocks([small, registeredBlock({ id: '先' })], null)[0]?.id, '先'))
test('見えていないブロックだけなら空になる', () => assert.deepEqual(rankCandidateBlocks([registeredBlock({ id: '外', visibleHeight: 0 })], null), []))
test('閉じたブロックは操作していても含まれない', () => assert.deepEqual(rankCandidateBlocks([registeredBlock({ id: '閉', isOpen: false })], '閉'), []))
test('開いたモーダルは高さによらず最後の登録だけ返る', () => assert.deepEqual(rankCandidateBlocks([large, registeredBlock({ id: '前', isModal: true }), registeredBlock({ id: '後', isModal: true, registrationOrder: 2, visibleHeight: 0 })], null).map(b => b.id), ['後']))
test('候補が多くても三件まで返る', () => assert.equal(rankCandidateBlocks(['1','2','3','4'].map(id => registeredBlock({ id })), null).length, 3))
test('返した条件を変更しても入力は変わらない', () => {
    const candidate = rankCandidateBlocks([small], null)[0]
    if (candidate) candidate.conditions['地域'] = '変更'
    assert.deepEqual(small.conditions, {})
})
test('操作IDがnullや未登録でも高さ順で返る', () => {
    for (const id of [null, '未知']) assert.equal(rankCandidateBlocks([small, large], id)[0]?.id, large.id)
})
test('割合ではなく見えている高さ300pxが100pxより優先される', () => assert.equal(rankCandidateBlocks([small, large], null)[0]?.id, large.id))
const heightCases: [string, {top:number;bottom:number}[], number][] = [
    ['全体が画面内なら高さそのもの', [{top:10,bottom:60}],50],
    ['上にはみ出した分を除く', [{top:-20,bottom:60}],60],
    ['下にはみ出した分を除く', [{top:60,bottom:120}],40],
    ['画面より大きければ画面の高さ', [{top:-20,bottom:120}],100],
    ['下端に接するだけならゼロ', [{top:100,bottom:120}],0],
    ['上端に接するだけならゼロ', [{top:-20,bottom:0}],0],
    ['一px入れば一px', [{top:99,bottom:120}],1],
    ['完全に上ならゼロ', [{top:-30,bottom:-10}],0],
    ['完全に下ならゼロ', [{top:120,bottom:150}],0],
    ['重複区間は二重に数えない', [{top:0,bottom:60},{top:50,bottom:100}],100],
    ['離れた区間の間は数えない', [{top:0,bottom:20},{top:80,bottom:100}],40],
    ['空の区間ならゼロ', [],0],
]
for (const [name, bounds, expected] of heightCases) test(name, () => assert.equal(calculateVisibleHeight(bounds,100),expected))
test('高さ比が0.9以上なら拮抗し未満ならしない', () => {
    assert.ok(findTiedCandidatePair([small, registeredBlock({id:'次',visibleHeight:90})],null))
    assert.equal(findTiedCandidatePair([small, registeredBlock({id:'次',visibleHeight:89})],null),null)
})
test('操作したブロックが見えていれば拮抗しない', () => assert.equal(findTiedCandidatePair([small, registeredBlock({id:'次'})], small.id),null))
test('モーダルまたは候補が一件以下なら拮抗しない', () => {
    for (const blocks of [[],[small],[small,registeredBlock({id:'窓',isModal:true})]]) assert.equal(findTiedCandidatePair(blocks,null),null)
})
test('指定候補だけ先頭へ移し他の順と入力を保つ', () => {
    const candidates = rankCandidateBlocks([large,small,registeredBlock({id:'三',visibleHeight:50})],null)
    const before = structuredClone(candidates)
    assert.deepEqual(promoteCandidateBlock(candidates,'小').map(b=>b.id),['小','大','三'])
    const unchanged = promoteCandidateBlock(candidates,'未知')
    assert.deepEqual(unchanged,candidates)
    assert.notEqual(unchanged,candidates)
    assert.deepEqual(candidates,before)
})
