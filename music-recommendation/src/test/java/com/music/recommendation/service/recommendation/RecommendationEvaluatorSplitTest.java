package com.music.recommendation.service.recommendation;

import com.music.recommendation.entity.UserSongInteraction;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * 评估切分逻辑单元测试
 *
 * 覆盖：
 *   1. 有效时间优先 last_played_at，缺失时回退 liked_at / created_at
 *   2. 时间切分留最后 N 条，且训练集至少保留 1 条
 *   3. 冷启动只保留最早 3 条训练，ground truth 截断为 5，其余全部移出训练集
 */
class RecommendationEvaluatorSplitTest {

    private static final LocalDateTime DAY1 = LocalDateTime.of(2026, 1, 1, 10, 0);

    private UserSongInteraction interaction(long id, long songId, LocalDateTime playedAt) {
        UserSongInteraction it = new UserSongInteraction();
        it.setId(id);
        it.setUserId(1L);
        it.setSongId(songId);
        it.setPlayCount(1);
        it.setIsLiked(false);
        it.setLastPlayedAt(playedAt);
        return it;
    }

    @Test
    @DisplayName("有效时间 - 优先 last_played_at")
    void effectiveTime_prefersLastPlayedAt() {
        UserSongInteraction it = interaction(1L, 101L, DAY1);
        it.setLikedAt(DAY1.plusDays(2));
        it.setCreatedAt(DAY1.minusDays(3));

        assertEquals(DAY1, RecommendationEvaluator.effectiveTime(it));
    }

    @Test
    @DisplayName("有效时间 - 无播放时间时回退 liked_at，再回退 created_at")
    void effectiveTime_fallbacks() {
        UserSongInteraction it = interaction(1L, 101L, null);
        it.setLikedAt(DAY1.plusDays(1));
        it.setCreatedAt(DAY1);
        assertEquals(DAY1.plusDays(1), RecommendationEvaluator.effectiveTime(it));

        it.setLikedAt(null);
        assertEquals(DAY1, RecommendationEvaluator.effectiveTime(it));

        it.setCreatedAt(null);
        assertEquals(LocalDateTime.MIN, RecommendationEvaluator.effectiveTime(it));
    }

    @Test
    @DisplayName("留出条数 - 20% 四舍五入，至少 1 条且训练集不为空")
    void holdoutSize_rules() {
        assertEquals(0, RecommendationEvaluator.holdoutSize(1));
        assertEquals(1, RecommendationEvaluator.holdoutSize(2));
        assertEquals(1, RecommendationEvaluator.holdoutSize(3));
        assertEquals(2, RecommendationEvaluator.holdoutSize(10));
        assertEquals(4, RecommendationEvaluator.holdoutSize(20));
    }

    @Test
    @DisplayName("时间切分 - 测试集是 last_played_at 最晚的 N 条")
    void timeHoldout_takesLatest() {
        List<UserSongInteraction> interactions = new ArrayList<>();
        // 故意打乱输入顺序
        for (int day = 5; day >= 1; day--) {
            interactions.add(interaction(day, 100 + day, DAY1.plusDays(day)));
        }
        Collections.shuffle(interactions);

        RecommendationEvaluator.HoldoutSplit split =
                RecommendationEvaluator.splitTimeHoldout(interactions);

        // 5 条交互 → 留 1 条，应该是第 5 天（songId=105）
        assertEquals(1, split.test.size());
        assertEquals(105L, split.test.get(0).getSongId());
        assertEquals(4, split.train.size());
        assertEquals(105L, split.testSongIds.iterator().next());
        assertEquals(List.of(5L), split.toRemoveIds);
    }

    @Test
    @DisplayName("冷启动切分 - 最早 3 条训练，ground truth 上限 5，其余全部移出")
    void coldStart_keepsEarliestThree() {
        List<UserSongInteraction> interactions = new ArrayList<>();
        for (int day = 1; day <= 10; day++) {
            interactions.add(interaction(day, 200 + day, DAY1.plusDays(day)));
        }
        Collections.shuffle(interactions);

        RecommendationEvaluator.ColdStartSplit split =
                RecommendationEvaluator.splitColdStart(interactions);

        // 训练集：第 1-3 天
        assertEquals(3, split.train.size());
        assertEquals(List.of(1L, 2L, 3L),
                split.train.stream().map(UserSongInteraction::getId).sorted().toList());

        // ground truth：第 4-8 天（上限 5）
        assertEquals(5, split.groundTruth.size());
        assertEquals(List.of(4L, 5L, 6L, 7L, 8L),
                split.groundTruth.stream().map(UserSongInteraction::getId).sorted().toList());

        // 非训练交互全部移出：第 4-10 天，共 7 条
        assertEquals(7, split.toRemoveIds.size());
        assertEquals(List.of(4L, 5L, 6L, 7L, 8L, 9L, 10L),
                split.toRemoveIds.stream().sorted().toList());
    }
}
